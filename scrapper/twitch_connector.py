"""
Twitch-native connector — the FREE, confidence-1.0 edges of the media graph.

For a broadcaster's recent clips, Twitch Helix already gives each clip's
`video_id` + `vod_offset` + `view_count` (verified: recent clips have these;
old clips lose them when the source VOD expires). So we can write exact
clip -> VOD edges with NO alignment needed — these are also the GROUND TRUTH
used to score the cross-platform aligner later.

Populates media_nodes (VOD + clip) and media_edges (offset, confidence=1.0,
method='twitch_native'). No video download / fingerprinting here — the offset is
native; fingerprinting of VOD windows happens in the M3 miner.
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
import re
import datetime as dt
import requests
from database_models import MediaNode, MediaEdge

API = "https://api.twitch.tv/helix"


def _parse_twitch_duration(s):
    """'3h21m12s' -> seconds."""
    if not s:
        return None
    m = re.fullmatch(r'(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?', s.strip())
    if not m or not any(m.groups()):
        return None
    h, mi, se = (int(g) if g else 0 for g in m.groups())
    return h * 3600 + mi * 60 + se


def _upsert_node(db, platform, media_type, external_id, **fields):
    """Get-or-create a MediaNode by (platform, external_id); refresh metrics."""
    node = (db.query(MediaNode)
            .filter_by(platform=platform, external_id=str(external_id)).first())
    if node is None:
        node = MediaNode(platform=platform, media_type=media_type,
                         external_id=str(external_id), **fields)
        db.add(node)
        db.flush()
    else:
        for k, v in fields.items():
            if v is not None:
                setattr(node, k, v)
    return node


def _upsert_edge(db, child, parent, offset, confidence, method, detail=None):
    edge = (db.query(MediaEdge)
            .filter_by(child_id=child.id, parent_id=parent.id).first())
    if edge is None:
        edge = MediaEdge(child_id=child.id, parent_id=parent.id, offset_seconds=offset,
                         confidence=confidence, method=method, detail=detail)
        db.add(edge)
    else:
        edge.offset_seconds, edge.confidence, edge.method = offset, confidence, method
        edge.detail = detail
    return edge


def ingest_creator_vods(login, twitch, db, max_vods=100, video_type="archive"):
    """Ingest a creator's VODs as SOURCE MediaNodes (Helix Get Videos). Default
    type='archive' = full streams; verify availability per-creator (big partners
    keep archives for months/years, small channels expire in ~14-60d). General —
    `login` is any channel. Returns a summary dict."""
    H = {"Client-Id": twitch.twitch_id, "Authorization": f"Bearer {twitch.access_token}"}
    u = requests.get(f"{API}/users", params={"login": login}, headers=H, timeout=30).json()
    if not u.get("data"):
        return {"error": f"no such channel: {login}"}
    bid = u["data"][0]["id"]
    vods, cursor = [], None
    while len(vods) < max_vods:
        p = {"user_id": bid, "type": video_type, "first": 100}
        if cursor:
            p["after"] = cursor
        r = requests.get(f"{API}/videos", params=p, headers=H, timeout=30).json()
        batch = r.get("data", [])
        vods += batch
        cursor = r.get("pagination", {}).get("cursor")
        if not cursor or not batch:
            break
    now = dt.datetime.now(dt.timezone.utc)
    n = 0
    for v in vods[:max_vods]:
        _upsert_node(db, "twitch", "vod", v["id"],
                     url=v.get("url"), title=(v.get("title") or "")[:500],
                     duration=_parse_twitch_duration(v.get("duration")),
                     creator_handle=login, views=v.get("view_count"),
                     metrics_captured_at=now)
        n += 1
    db.commit()
    return {"channel": login, "type": video_type, "vods_ingested": n}


def connect_recent_clips(login, twitch, db, days=14, max_clips=300):
    """Pull a broadcaster's recent clips, write VOD+clip nodes + native edges.
    `twitch` is a TwitchAnalyzer (for auth). Returns a summary dict."""
    H = {"Client-Id": twitch.twitch_id, "Authorization": f"Bearer {twitch.access_token}"}
    u = requests.get(f"{API}/users", params={"login": login}, headers=H, timeout=30).json()
    if not u.get("data"):
        return {"error": f"no such channel: {login}"}
    bid = u["data"][0]["id"]
    started = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. paginate recent clips
    clips, cursor = [], None
    while len(clips) < max_clips:
        p = {"broadcaster_id": bid, "started_at": started, "first": 100}
        if cursor:
            p["after"] = cursor
        r = requests.get(f"{API}/clips", params=p, headers=H, timeout=30).json()
        batch = r.get("data", [])
        clips += batch
        cursor = r.get("pagination", {}).get("cursor")
        if not cursor or not batch:
            break

    # 2. keep only clips whose source VOD still exists (offset present)
    usable = [c for c in clips if c.get("video_id") and c.get("vod_offset") is not None]

    # 3. fetch VOD metadata in batches of 100
    vod_ids = list({c["video_id"] for c in usable})
    vod_meta = {}
    for i in range(0, len(vod_ids), 100):
        ids = vod_ids[i:i + 100]
        r = requests.get(f"{API}/videos", params=[("id", v) for v in ids], headers=H, timeout=30).json()
        for v in r.get("data", []):
            vod_meta[v["id"]] = v

    # 4. upsert VOD nodes
    vod_nodes = {}
    now = dt.datetime.now(dt.timezone.utc)
    for vid, m in vod_meta.items():
        vod_nodes[vid] = _upsert_node(
            db, "twitch", "vod", vid,
            url=m.get("url"), title=(m.get("title") or "")[:500],
            duration=_parse_twitch_duration(m.get("duration")),
            creator_handle=login, views=m.get("view_count"), metrics_captured_at=now)

    # 5. upsert clip nodes + native edges
    edges = 0
    for c in usable:
        parent = vod_nodes.get(c["video_id"])
        if parent is None:        # VOD metadata missing (expired between calls)
            continue
        clip_node = _upsert_node(
            db, "twitch", "clip", c["id"],
            url=c.get("url"), title=(c.get("title") or "")[:500],
            duration=int(c.get("duration") or 0), creator_handle=login,
            views=c.get("view_count"), metrics_captured_at=now)
        # vod_offset is where the clip ENDS (Twitch captures the seconds before the
        # clipper clicks), so the content START = vod_offset - clip_duration.
        start = max(0.0, float(c["vod_offset"]) - float(c.get("duration") or 0))
        _upsert_edge(db, clip_node, parent, start, 1.0, "twitch_native",
                     detail={"views": c.get("view_count"), "created_at": c.get("created_at"),
                             "vod_offset_end": c.get("vod_offset"), "clip_duration": c.get("duration")})
        edges += 1
    db.commit()
    return {
        "channel": login, "clips_seen": len(clips), "usable": len(usable),
        "expired_skipped": len(clips) - len(usable),
        "vod_nodes": len(vod_nodes), "edges_written": edges,
    }
