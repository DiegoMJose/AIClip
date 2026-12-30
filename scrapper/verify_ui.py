"""
Verification UI — human-in-the-loop gate for the media graph.

Shows each proposed alignment edge: the CHILD clip (watch it) and a link to the
SOURCE at the matched offset (click → jump to that exact moment). You confirm or
reject. ONLY confirmed edges are trusted downstream, so bad alignments never reach
the training corpus — no need to reset anything.

Run (from the scrapper/ dir, using the venv python — NOT bare `uvicorn`, which is
the Homebrew one that lacks deps):
    cd scrapper && ../venv/bin/python -m uvicorn verify_ui:app --host 127.0.0.1 --port 8000 --reload
then open http://localhost:8000
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, RedirectResponse

import src.database_models as dm
from src.database_models import MediaNode, MediaEdge

app = FastAPI()
_engine = dm.create_database_engine()


_LEAD = 1.5   # land a touch BEFORE the clip's content start, for context


def _source_link(src, offset):
    o = max(0, int(round(float(offset or 0) - _LEAD)))   # offset = content START; nudge back a touch
    if src.platform == "twitch":
        return f"{src.url}?t={o // 3600}h{(o % 3600) // 60}m{o % 60}s"
    sep = "&" if "?" in (src.url or "") else "?"
    return f"{src.url}{sep}t={o}s"


PAGE = """<!doctype html><html><head><meta charset=utf-8>
<title>Alignment verification</title>
<style>
 body{{font-family:-apple-system,system-ui,sans-serif;max-width:900px;margin:24px auto;color:#1a1a1a}}
 .e{{border:1px solid #ddd;border-radius:10px;padding:14px 16px;margin:12px 0}}
 .meta{{color:#666;font-size:13px;margin:4px 0}}
 .conf{{font-weight:600}} a{{color:#1769d8;text-decoration:none}} a:hover{{text-decoration:underline}}
 .ok{{background:#e7f6ec;color:#176c33}} .no{{background:#fdeaea;color:#a32020}}
 button{{border:0;border-radius:8px;padding:8px 16px;font-size:14px;cursor:pointer;margin-right:8px}}
 .head{{display:flex;justify-content:space-between;align-items:center}}
 .pill{{font-size:12px;padding:2px 8px;border-radius:12px;background:#eef}}
</style></head><body>
<h2>Alignment verification <span class=meta>({n} pending)</span></h2>
<p class=meta>Your only job: confirm the scraper found the <b>right source</b> — watch the clip, open the source at its
timestamp, and check the clip really came from that moment. You're validating the <b>data</b> (so training only
learns from true clip→source pairs), not grading the audio/visual match. Confidence-1.0 (Twitch ground truth)
edges auto-pass and aren't shown — only edges needing review appear here.</p>
{rows}
{empty}
</body></html>"""

ROW = """<div class=e>
 <div class=head>
   <div><b>{ctitle}</b> <span class=pill>{method}</span></div>
   <div class=conf>conf {conf:.2f}</div>
 </div>
 <div class=meta>clip: <a href="{curl}" target=_blank>▶ watch clip</a>
   ({cplat} · {cviews} views)</div>
 <div class=meta>source: <a href="{slink}" target=_blank>↗ open "{stitle}" @ {tstamp}</a> ({splat})</div>
 <form method=post style="margin-top:8px">
   <button class=ok formaction="/verify/{eid}">✓ Correct</button>
   <button class=no formaction="/reject/{eid}">✗ Wrong</button>
 </form>
</div>"""


@app.get("/", response_class=HTMLResponse)
def index():
    db = dm.get_session(_engine)
    try:
        # conf == 1.0 = Twitch-native ground truth → auto-passed, never shown.
        # Only surface edges that genuinely need a human (confidence < 1.0).
        edges = (db.query(MediaEdge)
                 .filter(MediaEdge.verified.is_(False), MediaEdge.confidence < 1.0)
                 .order_by(MediaEdge.confidence.desc()).limit(50).all())
        rows = ""
        for e in edges:
            c = db.get(MediaNode, e.child_id)
            s = db.get(MediaNode, e.parent_id)
            if not c or not s:
                continue
            o = int(e.offset_seconds or 0)
            rows += ROW.format(
                ctitle=(c.title or "clip")[:70],
                method=(e.method or "?") + (f" · {e.relation}" if e.relation else ""),
                conf=e.confidence or 0.0, curl=c.url, cplat=c.platform,
                cviews=f"{c.views:,}" if c.views else "?",
                slink=_source_link(s, o), stitle=(s.title or "source")[:40],
                tstamp=f"{o//3600}h{(o%3600)//60:02d}m{o%60:02d}s", splat=s.platform, eid=e.id)
        empty = "" if rows else "<p>Nothing pending — all edges verified. 🎉</p>"
        return PAGE.format(n=len(edges), rows=rows, empty=empty)
    finally:
        db.close()


@app.post("/verify/{edge_id}")
def verify(edge_id: str):
    db = dm.get_session(_engine)
    try:
        e = db.get(MediaEdge, edge_id)
        if e:
            e.verified = True
            db.commit()
    finally:
        db.close()
    return RedirectResponse("/", status_code=303)


@app.post("/reject/{edge_id}")
def reject(edge_id: str):
    db = dm.get_session(_engine)
    try:
        e = db.get(MediaEdge, edge_id)
        if e:
            db.delete(e)
            db.commit()
    finally:
        db.close()
    return RedirectResponse("/", status_code=303)
