"""
TikTok scraper — collects a creator's TikToks into the media graph as nodes.
COLLECTION ONLY (no alignment, no training).

Honest note: TikTok has no clean public content API, so this goes through Apify
(the clockworks/tiktok-scraper actor you already use). That makes it *simple to
code* but it COSTS Apify credits per run and the actor can be slow/rate-limited —
so it's the most operationally fragile of the three platforms, run sparingly.

TikToks are children to be aligned back to a source (a Twitch VOD or YouTube
video) by the aligner; the playCount here is the destination-platform label.
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
import datetime as dt

from twitch_connector import _upsert_node   # shared get-or-create for MediaNode

ACTOR_ID = "clockworks/tiktok-scraper"


def scrape_tiktok_profile(username, db, apify_key, max_items=30):
    """Scrape @username's recent TikToks → upsert MediaNodes (media_type='short').
    Returns a summary dict. `username` is the handle without '@'."""
    from apify_client import ApifyClient

    username = username.lstrip("@")
    client = ApifyClient(apify_key)
    run_input = {
        "profiles": [username],
        "resultsPerPage": max_items,
        "shouldDownloadVideos": False,
        "shouldDownloadCovers": False,
        "proxyConfiguration": {"useApifyProxy": True},
    }
    run = client.actor(ACTOR_ID).call(run_input=run_input)
    items = list(client.dataset(run["defaultDatasetId"]).iterate_items(limit=max_items))

    now = dt.datetime.now(dt.timezone.utc)
    n = 0
    for it in items:
        vid = it.get("id")
        if not vid:
            continue
        vm = it.get("videoMeta", {}) or {}
        dur = vm.get("duration")
        _upsert_node(
            db, "tiktok", "short", vid,
            url=it.get("webVideoUrl") or it.get("url"),
            title=(it.get("text") or "")[:500],
            duration=int(dur) if dur else None,
            creator_handle=username,
            views=it.get("playCount"),
            likes=it.get("diggCount"),
            comments=it.get("commentCount"),
            shares=it.get("shareCount"),
            metrics_captured_at=now,
        )
        n += 1
    db.commit()
    return {"username": username, "tiktoks_ingested": n}
