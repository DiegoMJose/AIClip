"""
process_creator — one command that runs the whole corpus pipeline for a creator:

  1. INGEST across platforms (Twitch VODs+clips, YouTube videos+shorts, TikToks)
  2. INDEX every long-form node as a potential SOURCE (into landmark_index)
  3. TRACE every other node as a potential CHILD (find_source → edges → verify queue)

The graph is a cross-platform MESH, not a hierarchy: a node can be both a source
(indexed) and a child (traced) — a YouTube video can trace back to a Twitch VOD AND
be the source a TikTok was clipped from. So we index long-form broadly and trace
broadly; edges form in any direction. Twitch clips already carry native edges, and
self-matches are excluded.

A "corpus run" = looping process_creator over a seed list of creators.
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
from database_models import MediaNode, MediaEdge
from twitch_connector import ingest_creator_vods, connect_recent_clips
from youtube_scraper import scrape_youtube_channel, refresh_missing_views
from shazam import index_source_landmarks, index_source_transcript, trace_child_segments

SOURCE_MIN_SECONDS = 120   # long enough to plausibly BE a source for something shorter


def catalog_creator(handle, db, twitch, apify_key=None, clip_days=400):
    """CATALOG-ONLY acquisition: ingest metadata across all three platforms into the DB
    as nodes — NO indexing, NO tracing, NO Whisper, NO downloads-to-fingerprint. Twitch
    clips arrive PRE-LABELED (native clip↔VOD edges, free training data). This is the
    cheap/fast pass (seconds per creator, laptop-fine) DECOUPLED from the compute-heavy
    shazam, which runs later in bulk. Returns a per-platform count summary."""
    s = {"handle": handle}
    try:
        s["twitch_vods"] = ingest_creator_vods(handle, twitch, db).get("vods_ingested", 0)
    except Exception as e:
        s["twitch_vods_err"] = str(e)
    try:
        s["twitch_clips"] = connect_recent_clips(handle, twitch, db, days=clip_days)
    except Exception as e:
        s["twitch_clips_err"] = str(e)
    try:
        s["youtube"] = scrape_youtube_channel(handle, db)
    except Exception as e:
        s["youtube_err"] = str(e)
    if apify_key:
        try:
            from tiktok_scraper import scrape_tiktok_profile
            s["tiktok"] = scrape_tiktok_profile(handle, db, apify_key)
        except Exception as e:
            s["tiktok_err"] = str(e)
    try:
        refresh_missing_views(db, platform="youtube", limit=200)   # real view labels (metadata only)
    except Exception as e:
        s["youtube_views_err"] = str(e)
    return s


def catalog_creators(handles, db, twitch, apify_key=None, clip_days=400):
    """The cheap acquisition pass over a SEED LIST — build the whole catalog before any
    shazam. Returns a list of per-creator summaries."""
    return [catalog_creator(h, db, twitch, apify_key=apify_key, clip_days=clip_days) for h in handles]


def process_creator(handle, db, twitch, apify_key=None,
                    index_limit=30, trace_limit=60, clip_days=400, with_transcript=False):
    """Ingest + index + trace one creator. Returns a summary. Heavy (downloads +
    indexing); edges land in the verify queue (verified=False) for human review."""
    # --- 1. INGEST (collect nodes) — the cheap catalog pass, reused ---
    s = catalog_creator(handle, db, twitch, apify_key=apify_key, clip_days=clip_days)

    # --- 2. INDEX long-form nodes as potential SOURCES (dual-role: traced below too) ---
    sources = (db.query(MediaNode)
               .filter(MediaNode.creator_handle == handle,
                       MediaNode.duration >= SOURCE_MIN_SECONDS)
               .limit(index_limit).all())
    indexed = txt_indexed = 0
    for src in sources:
        try:
            r = index_source_landmarks(src, db)
            if r.get("landmarks") or r.get("status") == "already_indexed":
                indexed += 1
                src.index_status = "done"   # keep the worker queue consistent
        except Exception as e:
            src.index_status = "failed"
            print(f"   audio-index {src.platform}/{src.external_id} failed: {e}")
        if with_transcript:                  # opt-in: Whisper-heavy, enables TikTok audio-swap tracing
            try:
                if index_source_transcript(src, db).get("ngrams"):
                    txt_indexed += 1
            except Exception as e:
                print(f"   transcript-index {src.platform}/{src.external_id} failed: {e}")
    s["sources_indexed"] = indexed
    s["sources_transcript_indexed"] = txt_indexed

    # --- 3. TRACE every un-edged non-VOD node as a potential CHILD ---
    # (Twitch VODs = canonical originals, not traced; everything else — YouTube
    #  videos, shorts, clips, TikToks — could be a child of something longer.)
    edged = db.query(MediaEdge.child_id)
    children = (db.query(MediaNode)
                .filter(MediaNode.creator_handle == handle,
                        MediaNode.media_type != "vod",
                        ~MediaNode.id.in_(edged))
                .limit(trace_limit).all())
    traced = no_source = failed = 0
    for c in children:
        try:
            r = trace_child_segments(c, db)
            if r["status"] in ("traced", "already_edged"):
                traced += 1
                c.trace_status = "done"     # keep the worker queue consistent
            elif r["status"] == "no_source":
                no_source += 1
                c.trace_status = "no_source"
            else:
                failed += 1
                c.trace_status = "failed"
                # keep the REASON: 'failed' with no error reads the same as a silent miss
                c.work_error = str(r.get("error") or r["status"])[:500]
        except Exception as e:
            failed += 1
            c.trace_status = "failed"
            c.work_error = f"{type(e).__name__}: {e}"[:500]
    db.commit()
    s.update(traced=traced, no_source=no_source, trace_failed=failed)
    return s
