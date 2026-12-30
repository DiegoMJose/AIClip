"""Claim-queue worker — parallel-safe scrape/shazam processing.

Two job types over MediaNode's work-queue columns:
  index — long-form sources (vod/video, >=120s) -> index_source_landmarks
  trace — everything else -> trace_child_segments (the upgraded tracer)

Workers claim one node at a time with SELECT ... FOR UPDATE SKIP LOCKED, so any
number of workers (capped at 3 — laptop constraint, see VALIDATION_BRIEF.md) never
collide, and a crashed worker's claim expires after CLAIM_TTL_MIN and gets retried.

Run (from scrapper/, venv python — never bare python):
    ../venv/bin/python worker.py trace                # one worker, run until queue empty
    ../venv/bin/python worker.py index --limit 20     # index 20 sources, then stop
    ../venv/bin/python worker.py trace --workers 2    # 2 processes (max 3)
Queue state:
    ../venv/bin/python worker.py status
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
import time
import argparse
import datetime as dt

from sqlalchemy import or_, and_, func

import database_models as dm
from database_models import MediaNode
from shazam import index_source_landmarks, trace_child_segments

CLAIM_TTL_MIN = 90     # a claim older than this is presumed crashed -> reclaimable
MAX_WORKERS = 3        # hard cap: >3 heavy processes froze this machine before
SOURCE_MIN_SECONDS = 120
PREFLIGHT_MIN_LANDMARKS = 50   # healthy stack measures ~940 on the test signal; this floor
                               # only has to separate "working" from "returning nothing"


def preflight():
    """Prove the audio stack actually works BEFORE claiming any work.

    A broken librosa/numba/ffmpeg install does not crash the tracer — it makes every
    trace return `no_source`, so a whole run finishes 'successfully' having found
    nothing. That failure is invisible in the output and expensive at scale, so we
    fail here on row zero instead: synthesize a tone, landmark it, and refuse to start
    if it yields nothing."""
    import subprocess, tempfile, os
    import media_fingerprint as mf
    tmp = tempfile.mkdtemp(prefix="preflight_")
    wav = os.path.join(tmp, "tone.wav")
    try:
        # pink noise: broadband, so it yields plenty of spectral peaks (measured ~940
        # landmarks on a healthy stack). A pure tone yields far fewer and would make the
        # floor below fragile.
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                        "-i", "anoisesrc=d=3:c=pink:a=0.8:r=22050", "-ac", "1", wav],
                       check=True, timeout=120)
        lm = mf.audio_landmarks(wav)
        if len(lm) < PREFLIGHT_MIN_LANDMARKS:
            raise RuntimeError(f"audio_landmarks returned {len(lm)} landmarks on a known-good "
                               f"3 s noise clip (expected >= {PREFLIGHT_MIN_LANDMARKS})")
        print(f"[preflight] audio stack OK ({len(lm)} landmarks on the test signal)", flush=True)
    except Exception as e:
        raise SystemExit(
            f"[preflight] FAILED: {type(e).__name__}: {e}\n"
            "  The audio fingerprinting stack is broken. Refusing to start — every trace\n"
            "  would silently return 'no_source'. Check ffmpeg + librosa/numba in the venv\n"
            "  (and that no scratch file shadows an installed package name).")
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def _now():
    return dt.datetime.now(dt.timezone.utc)


def _eligible(q, job):
    stale = _now() - dt.timedelta(minutes=CLAIM_TTL_MIN)
    if job == "index":
        return q.filter(MediaNode.media_type.in_(("vod", "video")),
                        MediaNode.duration >= SOURCE_MIN_SECONDS,
                        or_(MediaNode.index_status == "pending",
                            and_(MediaNode.index_status == "claimed",
                                 MediaNode.index_claimed_at < stale)))
    return q.filter(MediaNode.media_type != "vod",
                    or_(MediaNode.trace_status == "pending",
                        and_(MediaNode.trace_status == "claimed",
                             MediaNode.trace_claimed_at < stale)))


def claim(db, job):
    """Atomically claim one node (SKIP LOCKED -> concurrent workers never collide).
    Returns the claimed node or None if the queue is empty."""
    node = (_eligible(db.query(MediaNode), job)
            .order_by(MediaNode.scraped_at.desc())
            .with_for_update(skip_locked=True)
            .limit(1).first())
    if node is None:
        db.commit()
        return None
    if job == "index":
        node.index_status, node.index_claimed_at = "claimed", _now()
    else:
        node.trace_status, node.trace_claimed_at = "claimed", _now()
    db.commit()               # releases the row lock; the claim persists
    return node


def _process(node, db, job, headers=None):
    """Run the job; map its outcome to a queue status."""
    if job == "index":
        r = index_source_landmarks(node, db)
        ok = bool(r.get("landmarks")) or r.get("status") == "already_indexed"
        return ("done" if ok else "failed"), r
    r = trace_child_segments(node, db, headers=headers)
    st = r.get("status")
    if st in ("traced", "already_edged"):
        return "done", r
    if st == "no_source":
        return "no_source", r
    if st == "too_short":
        return "skip", r
    return "failed", r        # download_failed etc. — retryable by resetting to pending


def run_worker(job, limit=None, sleep_empty=60, once=False, headers=None):
    preflight()               # never claim work with a broken audio stack
    engine = dm.create_database_engine()
    processed = 0
    outcomes = {}
    while limit is None or processed < limit:
        db = dm.get_session(engine)
        try:
            node = claim(db, job)
            if node is None:
                if once:
                    print(f"[{job}] queue empty — stopping", flush=True)
                    break
                db.close()
                time.sleep(sleep_empty)
                continue
            print(f"[{job}] {node.platform}/{node.media_type} {node.external_id} "
                  f"'{(node.title or '')[:40]}'", flush=True)
            try:
                status, r = _process(node, db, job, headers=headers)
                err = r.get("error")
            except Exception as e:
                db.rollback()
                status, err, r = "failed", f"{type(e).__name__}: {e}", {}
            if job == "index":
                node.index_status = status
            else:
                node.trace_status = status
            node.work_error = (str(err)[:500] if err else None)
            db.commit()
            summary = {k: r.get(k) for k in ("landmarks", "sources", "status") if k in r}
            print(f"[{job}]   -> {status} {summary}", flush=True)
            outcomes[status] = outcomes.get(status, 0) + 1
            processed += 1
            _warn_if_mostly_empty(job, outcomes, processed)
        finally:
            db.close()
    print(f"[{job}] finished: {processed} processed {outcomes}", flush=True)
    return processed


_EMPTY_RUN_MIN, _EMPTY_RUN_FRAC = 20, 0.9


def _warn_if_mostly_empty(job, outcomes, processed):
    """Second line of defence behind preflight(). A partial breakage (one codec, one
    platform, an expired cookie) passes the boot check but still turns most of a run
    into empty results. Say so loudly rather than letting it read as a clean run."""
    if job != "trace" or processed != _EMPTY_RUN_MIN:
        return                      # check once, at the threshold — not every row
    empty = outcomes.get("no_source", 0)
    if empty / processed >= _EMPTY_RUN_FRAC:
        print(f"[{job}] *** WARNING: {empty}/{processed} traces returned no_source. "
              f"That is the signature of a broken decode path or bad downloads, not a "
              f"normal miss rate. Verify a KNOWN-GOOD child before trusting this run.",
              flush=True)


def queue_status():
    db = dm.get_session(dm.create_database_engine())
    try:
        for job in ("index", "trace"):
            col = getattr(MediaNode, f"{job}_status")
            print(f"{job}:", dict(db.query(col, func.count()).group_by(col).all()))
        stale = _now() - dt.timedelta(minutes=CLAIM_TTL_MIN)
        stuck = (db.query(func.count(MediaNode.id))
                 .filter(or_(and_(MediaNode.index_status == "claimed", MediaNode.index_claimed_at < stale),
                             and_(MediaNode.trace_status == "claimed", MediaNode.trace_claimed_at < stale)))
                 .scalar())
        print(f"stale claims (auto-reclaimed on next run): {stuck}")
    finally:
        db.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Claim-queue worker for scrape/shazam jobs")
    ap.add_argument("job", choices=("index", "trace", "status"))
    ap.add_argument("--limit", type=int, default=None, help="stop after N items")
    ap.add_argument("--workers", type=int, default=1, help=f"parallel processes (max {MAX_WORKERS})")
    ap.add_argument("--forever", action="store_true",
                    help="keep polling when the queue empties (default: stop)")
    args = ap.parse_args()

    if args.job == "status":
        queue_status()
        _sys.exit(0)

    n = max(1, min(args.workers, MAX_WORKERS))
    if args.workers > MAX_WORKERS:
        print(f"--workers capped at {MAX_WORKERS} (machine constraint)", flush=True)
    if n == 1:
        run_worker(args.job, limit=args.limit, once=not args.forever)
    else:
        import multiprocessing as mp
        procs = [mp.Process(target=run_worker, args=(args.job,),
                            kwargs={"limit": args.limit, "once": not args.forever})
                 for _ in range(n)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
