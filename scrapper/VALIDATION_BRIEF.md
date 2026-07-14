# TASK: Validate the "shazam" clip-tracer against every test case, then report

You are working in `/Users/diegojose/beyond_images/`. **Read this fully before running anything.**

## Mission

This project's differentiator is a **content-based tracer ("shazam")**: given any clip on any
platform, find its true **SOURCE(s)** — the original video/VOD it was cut from — and the exact
**TIMESTAMP**, surviving re-encoding, reframing, audio swaps, editing, compilations, and
cross-platform reposting. **Your job: prove it hits every test case below on real data with
verifiable ground truth, and honestly characterize where it fails.** Do NOT hand-wave a pass —
every "hit" must be checked against a known answer. A genuine failure, clearly characterized,
is a more valuable result than a soft pass.

## Repo map & how to run

- Two dirs: `src/` (ML pipeline + shared `database_models.py`, `deeplearning.py`) and
  `scrapper/` (the tracer).
- **Always** use `/Users/diegojose/beyond_images/venv/bin/python`. Never bare `python`/`uvicorn`.
- Standalone scripts (put them in `/tmp`) must start with:
  `import sys; sys.path.insert(0,"/Users/diegojose/beyond_images/src"); sys.path.insert(0,"/Users/diegojose/beyond_images/scrapper")`
- DB: local Postgres `viral_clipper_dev` via `database_models.create_database_engine()` /
  `get_session()`. Tables: `MediaNode`, `MediaEdge` (`child_id`,`parent_id`,`offset_seconds`,
  `method`,`verified`,`detail`), `LandmarkIndex`, `TranscriptIndex`.
- Downloads: `yt-dlp` via `[sys.executable,"-m","yt_dlp"]`. Helpers in `scrapper/aligner.py`:
  `_ytdl(url,out,timeout=)` (video), `_ytdl_section(url,start,end,out,audio_only=True)`.
- **Read these first** to learn the real signatures: `scrapper/shazam.py`,
  `scrapper/media_fingerprint.py`, `scrapper/aligner.py`, `scrapper/corpus.py`.
- Key functions: `shazam.index_source_landmarks(node,db,span=(start,end))`,
  `shazam.find_source(clip_path,db,exclude_source_id=)` → ranked
  `[{source_id,offset,matches,score,concentration}]`, `shazam.find_source_by_motion(clip_path,db)`,
  `shazam.trace_child(node,db,force=True)`; `media_fingerprint.audio_landmarks(path)`,
  `audio_landmarks_chunked(path)`, `motion_curve(path)->(curve,dt)`,
  `match_audio_landmarks(clip_lm,src_lm)->(offset,score)`,
  `match_motion(clip_curve,src_curve,dt)->(offset,score)`, `match(clip,source)`;
  `aligner.align_clip_to_source(child_path,source_path)` (works on LOCAL paths), `fuse_signals`.
- Signals: **audio landmarks** (Shazam peak-pairs, primary), **motion curve** (frame-diff
  cross-correlation — audio-independent, survives re-encode/reframe), **transcript n-grams**
  (Whisper, VAD-gated), whole-frame pHash (weak, corroboration only).
  Noise floor for concentration ≈ 0.005; a real audio match is ≳ 0.3.

## ⚠️ CRITICAL PLUMBING FACTS (a fresh agent WILL trip on these — read twice)

1. **`trace_child` and `index_source_landmarks` download from `node.url` via yt-dlp.** They
   only work for real platform URLs. For **controlled ffmpeg pairs (cases 5–12), yt-dlp fails
   on local paths** — use Stub B below to index a local file straight into `LandmarkIndex`,
   then call `find_source(clip_path, db)` directly. For the confirm step on local pairs, call
   `aligner.align_clip_to_source(child_path, source_path)` — it takes local paths.
2. **`find_source_by_motion` reads only `node.motion_curve` bytes from the DB** — it never
   opens the stored video. So for motion tests you store the tiny curve (Stub B does), and the
   video file itself can and must be deleted. Do NOT use `index_source_motion` in tests (it
   keeps videos in `scrapper/source_store/`).
3. **Case 15 must be judged through `trace_child`'s full confirm path, not bare `find_source`.**
   Two clips sharing a trending song WILL align at a consistent offset → high audio
   concentration → `find_source` reports a hit *by design*. The rejection is supposed to come
   from the multi-signal confirm. Note the known weak spot: `fuse_signals` is an OR over
   AGREEING signals and does not penalize a disagreeing motion signal, so a lone strong audio
   score can clear `CONFIRM_MIN=0.55`. If case 15 false-accepts, that is a REAL finding —
   report it as such with the fused confidence and which signals agreed.
4. **Cleanup has FK ordering**: `landmark_index`/`transcript_index` rows reference
   `media_nodes`. Delete index rows first, then `media_edges`, then nodes (Stub B cleanup).

## Indexing strategy per source type

- **Long Twitch VODs**: audio-only span-indexing is sufficient to NARROW —
  `index_source_landmarks(node, db, span=(start,end))`. Do NOT index whole multi-hour VODs for
  a test; a ±10 min span around the known ground-truth offset proves the same thing at 5% of
  the cost. Visual still participates at CONFIRM: `trace_child` downloads the narrowed source
  region as video and `align_clip_to_source` runs motion+pHash+transcript there. Do not
  conclude "visual is unused for VODs" — check per case which signal carried the confirm
  (`detail.confirm.method`).
- **Short/medium sources** (clips, videos, reaction-length): index BOTH audio landmarks AND
  the motion curve (Stub B stores both), so `find_source_by_motion` can narrow when audio
  fails (cases 8–9).
- For audio-fail cases (audio-swap, muted reaction), the relevant source MUST have its motion
  curve stored or the motion fallback has nothing to correlate against.

## ⚠️ HARD CONSTRAINTS (a prior session froze this MacBook Air — do not repeat)

- **Run ONE heavy job at a time.** Never launch multiple scrape/trace processes concurrently.
  **`pkill` your job when done** and confirm nothing lingers (`ps -A | grep python`).
- **Sequential, or at most 3 worker processes.** Whisper + downloads saturate ~4 cores fast;
  4+ workers plus any second job = freeze.
- **Store NO source videos** — download to `/tmp`, delete after (motion curves in the DB are
  fine; they are a few KB).
- Indexing is idempotent (skips already-indexed sources). For multi-item runs, log attempted
  IDs to a file so a crash/interrupt resumes instead of restarting.
- Long jobs: run with `nohup ... &` and poll the logfile; don't block.

## THE TEST MATRIX

Construct a verifiable pair for each, index the source(s), trace the child, check source +
offset. For **every** case report: **HIT/MISS · which signal carried it
(audio/motion/transcript) · offset error vs ground truth · concentration/score.**

**Ground-truth sources (priority order):** (a) **Twitch clips carry the real VOD offset** —
`MediaEdge.method=='twitch_native'` gives clip→VOD ground truth for free (`offset_seconds` is
already the content START, pre-adjusted from Twitch's end-offset); (b) **controlled pairs** —
extract a window from a source with ffmpeg, re-encode it, trace it back (you know the answer);
(c) real known reposts (e.g. a clipper channel's reuploads).

**Positives (must find correct source + offset, ±15s):**

1. **Same creator, cross-platform (MAIN GOAL):** creator's YouTube Short / TikTok → the moment
   in their **own Twitch VOD**. For the *verifiable* version use Stub A (native `vod_offset`
   ground truth).
2. **Different creators, same platform:** a YouTube clipper's reupload → the *original*
   creator's YouTube video.
3. **Different platforms + different creators:** a clipper's TikTok of creator X → X's
   YouTube/Twitch source.
4. **Raw reupload:** TikTok reupload of a YouTube Short → the YouTube source (offset ≈ 0).
5. **Heavily edited / sections cut out:** take a source, extract a clip, delete a middle chunk
   (ffmpeg concat of two parts) → still find the source.
6. **Compilation (MULTIPLE sources):** concat clips from **3 different indexed sources** into
   one child → must return **3 segments, each mapped to the right source + offset** (Stub C).
7. **Multi-section, same source:** concat two non-adjacent windows of ONE source → **two
   segments, same source, both offsets** correct (Stub C).
8. **Reaction / partial playback:** a video that plays a ~3-min section of another video (rest
   cut) with the reactor's facecam/commentary → detect the embedded original + where it plays.
   Expect audio to carry only where the original is audible; characterize the muted-stretch
   limit (Stub C, windowed).
9. **Audio-swapped:** replace a clip's audio with an unrelated track (`ffmpeg -i v.mp4 -i
   song.mp3 -map 0:v -map 1:a -shortest`) → must still trace via **motion** (and/or transcript).
10. **Mirrored/flipped:** horizontally flip (`-vf hflip`). NOTE: if audio is untouched, audio
    carries it trivially — ALSO run the mirrored+audio-swapped combo so motion is actually
    exercised (motion curve is mirror-invariant by construction; verify it).
11. **Re-encoded / lower-res:** re-encode smaller (`-vf scale=480:-2 -crf 35`) → must still
    trace (motion ≈ 0.9+ expected).
12. **Sped-up/slowed (KNOWN-HARD):** 1.25× (`-vf setpts=PTS/1.25 -af atempo=1.25`) →
    characterize the degradation; not expected to fully pass (landmark Δt-quantization and
    motion time-scale both break; say by how much).

**Negatives (must NOT false-match — return `no_source`/reject):**

13. **Original content** not derived from any indexed source → `no_source`.
14. **Source-not-in-corpus:** a real clip whose true source is *not* indexed → `no_source`
    (not a false match to a similar indexed source from the same creator).
15. **Shared trending sound, unrelated clips:** two unrelated clips using the same audio →
    must NOT match each other. Judge via the full confirm path (see plumbing fact 3).
16. **Self-match:** an indexed node traced against the corpus → must exclude itself
    (`exclude_source_id`).

## Method note: WINDOWED matching (required for cases 5–8)

`find_source`/`trace_child` slide the *whole* child, which dilutes edited/compilation/reaction
children. Instead: compute each source's `audio_landmarks` + `motion_curve` **once**, chunk the
child into ~90s windows, and match each window against every source. **Group consecutive
windows that hit the same source at offsets progressing in step with child time into one
segment; distinct sources → separate segments.** A strong audio window (score ≳ 0.3) is a
confirmed detection even if neighbors are muted. Stub C below is this engine — use it, don't
reinvent it.

---

## STUB A — ground-truth check via Twitch-native offsets (case 1 backbone)

```python
import sys; sys.path.insert(0,"/Users/diegojose/beyond_images/src"); sys.path.insert(0,"/Users/diegojose/beyond_images/scrapper")
import os, tempfile, shutil
import database_models as dm
from database_models import MediaNode, MediaEdge
from shazam import index_source_landmarks, find_source
from aligner import _ytdl

db = dm.get_session(dm.create_database_engine())
edges = (db.query(MediaEdge).filter(MediaEdge.method == "twitch_native")
           .order_by(MediaEdge.created_at.desc()).limit(10).all())

for e in edges:
    clip, vod = db.get(MediaNode, e.child_id), db.get(MediaNode, e.parent_id)
    truth = float(e.offset_seconds)                    # content START in the VOD
    span = (max(0, truth - 600), truth + 600)          # ±10 min is plenty; never the whole VOD
    r = index_source_landmarks(vod, db, span=span)     # idempotent
    tmp = tempfile.mkdtemp(prefix="gt_")
    try:
        cf = os.path.join(tmp, "clip.mp4")
        _ytdl(clip.url, cf)
        hits = find_source(cf, db, exclude_source_id=clip.id)
        top = hits[0] if hits else None
        ok = top and top["source_id"] == vod.id and abs(top["offset"] - truth) <= 15
        print(f"{'HIT ' if ok else 'MISS'} clip={clip.external_id} truth={truth:.0f}s "
              f"got={top and top['offset']} conc={top and top['concentration']} "
              f"matches={top and top['matches']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
```

CAVEAT: span-indexing writes ABSOLUTE times, so offsets compare directly. If an edge's VOD has
expired (download fails), skip it and take the next — do not debug expired VODs.

## STUB B — index a LOCAL file as a source + cleanup (cases 5–12, 15)

```python
import uuid
import numpy as np
import media_fingerprint as mf
from database_models import MediaNode, MediaEdge, LandmarkIndex, TranscriptIndex

def index_local_source(path, db, title="local test source", with_motion=True):
    """Controlled-pair indexing: local file -> MediaNode(platform='test') + LandmarkIndex
    rows (+ motion curve bytes). find_source / find_source_by_motion then work normally."""
    node = MediaNode(platform="test", media_type="video",
                     external_id=f"local-{uuid.uuid4().hex[:10]}",
                     url=str(path), title=title, creator_handle="TEST")   # duration not needed
    db.add(node); db.flush()
    lm = mf.audio_landmarks_chunked(str(path))
    rows = [{"hash": int(h), "source_id": node.id, "t_seconds": float(t)} for h, t in lm]
    for i in range(0, len(rows), 5000):
        db.bulk_insert_mappings(LandmarkIndex, rows[i:i + 5000])
    if with_motion:
        cc, dt = mf.motion_curve(str(path))
        if len(cc) >= 8:
            node.motion_curve = np.asarray(cc, dtype=np.float32).tobytes()
            node.motion_dt = float(dt)
    db.commit()
    return node

def cleanup_test_nodes(db):
    """FK-ordered teardown of everything platform='test'. Run at the very end."""
    ids = [n.id for n in db.query(MediaNode).filter_by(platform="test")]
    if not ids:
        return 0
    db.query(LandmarkIndex).filter(LandmarkIndex.source_id.in_(ids)).delete(synchronize_session=False)
    db.query(TranscriptIndex).filter(TranscriptIndex.source_id.in_(ids)).delete(synchronize_session=False)
    db.query(MediaEdge).filter(MediaEdge.child_id.in_(ids) | MediaEdge.parent_id.in_(ids)).delete(synchronize_session=False)
    db.query(MediaNode).filter(MediaNode.id.in_(ids)).delete(synchronize_session=False)
    db.commit()
    return len(ids)
```

Children stay LOCAL files: call `find_source(child_path, db)` /
`find_source_by_motion(child_path, db)` directly; confirm with
`aligner.align_clip_to_source(child_path, source_path)`.

## STUB C — windowed segment mapper (cases 5–8; prototype for the tracer upgrade)

```python
import os, subprocess, tempfile, shutil
import media_fingerprint as mf

def _dur(path):
    r = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return float(r.stdout.strip() or 0)

def source_sig(path):
    """Precompute one source's signatures ONCE."""
    cc, dt = mf.motion_curve(str(path))
    return {"lm": mf.audio_landmarks_chunked(str(path)), "curve": cc, "dt": dt}

def segment_map(child_path, sources, win=90, hop=90, amin=0.25, mmin=0.5):
    """sources: {source_id: source_sig(...)}. Returns the multi-source segment map:
    [{source_id, child_start, child_end, src_offset_at_start, carried_by}]."""
    tmp, hits = tempfile.mkdtemp(prefix="segmap_"), []
    try:
        t, total = 0.0, _dur(child_path)
        while t < total - 5:
            w = os.path.join(tmp, f"w{int(t)}.mp4")
            subprocess.run(["ffmpeg", "-v", "quiet", "-ss", str(t), "-i", str(child_path),
                            "-t", str(win), "-c", "copy", "-y", w], check=True)
            wlm, (wcc, wdt) = mf.audio_landmarks(w), mf.motion_curve(w)
            best = None
            for sid, sig in sources.items():
                off, a = mf.match_audio_landmarks(wlm, sig["lm"])
                moff, m = (mf.match_motion(wcc, sig["curve"], wdt)
                           if len(wcc) >= 8 and len(sig["curve"]) >= 8 else (None, 0.0))
                if a >= amin or m >= mmin:
                    use_audio = a >= amin
                    cand = (max(a, m), sid, off if use_audio else moff,
                            "audio" if use_audio else "motion", a, m)
                    if best is None or cand[0] > best[0]:
                        best = cand
            if best and best[2] is not None:
                hits.append({"t": t, "sid": best[1], "off": best[2],
                             "by": best[3], "a": round(best[4], 3), "m": round(best[5], 3)})
            t += hop
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    segs = []
    for h in hits:   # group same-source windows whose offsets progress in step (±10s)
        if (segs and segs[-1]["source_id"] == h["sid"]
                and abs((h["off"] - segs[-1]["_off"]) - (h["t"] - segs[-1]["_t"])) <= 10):
            segs[-1].update(child_end=h["t"] + win, _off=h["off"], _t=h["t"])
        else:
            segs.append({"source_id": h["sid"], "child_start": h["t"], "child_end": h["t"] + win,
                         "src_offset_at_start": h["off"], "carried_by": h["by"],
                         "_off": h["off"], "_t": h["t"]})
    for s in segs:
        s.pop("_off"), s.pop("_t")
    return segs
```

NOTE: `-c copy` cuts on keyframes (a few seconds of slop — fine at ±15s tolerance). If a
window returns zero landmarks, re-encode that window (drop `-c copy`) before concluding "muted".

---

## Deliverable

A single markdown report (`scrapper/VALIDATION_REPORT.md`):

- **Pass/fail matrix**: case → PASS/FAIL/PARTIAL · signal that carried it · offset error · score.
- **Zero false positives on 13–16 is mandatory**; if one slips (case 15 is the likely one),
  flag it prominently with the fused confidence and which signals agreed — that is the
  headline finding, not a footnote.
- For 6/7 (and 8), show the recovered **segment map** (each source + child-range + source-offset).
- A short **"confirmed limits"** section (muted-reaction stretch length, speed-change
  tolerance, minimum matchable window, anything else observed).
- Concrete recommendations for the **tracer upgrade** (roadmap item 1 below), grounded in
  what the tests showed.
- **Leave the DB clean** (`cleanup_test_nodes`), delete `/tmp` artifacts, and kill all
  processes (`ps -A | grep python` must show nothing of yours).

## The next plans this validates (roadmap — build order; do NOT build these now)

1. **Tracer upgrade — windowed matching + multi-source segment map.** Make `trace_child` emit
   `[(source, child-range, source-offset, relation)]` instead of one best edge. Add a
   `relation` field (`clipped_from` = the container/own-Twitch vs `contains` =
   embedded/reacted originals), a per-edge segment list, and relax the `(child_id,parent_id)`
   unique constraint. *This test proves the method; Stub C is its prototype.*
2. **Corpus viewer front end** — extend `scrapper/verify_ui.py` into "browse the DB"
   (creators → sources → clips → edges). No ML.
3. **Catalog scrape** — `corpus.catalog_creators([...seed handles])` (metadata-only, cheap,
   laptop-safe) to fill nodes + free Twitch-native labeled pairs.
4. **Claim-queue + worker loop** — a `status` column + `SELECT … FOR UPDATE SKIP LOCKED` +
   `run_worker()`, so scraping/shazam parallelize safely and resume on crash.
5. **(Later, needs a cheap cloud VM + cloud Postgres)** run the shazam at scale off the
   laptop → **train the ML** (data-gated; ~719 free labeled pairs exist but need far more) →
   **clipper** → **product UI**.
