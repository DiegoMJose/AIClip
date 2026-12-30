# scrapper/ — the data-acquisition / "video Shazam" side

This folder builds the **training corpus**: scrape content across platforms, trace
clips back to their source by content, and feed verified clip↔source links into the
DB. It is **separate from the product** (`../src/`), which finds suggested clips for
a creator's own video.

## The two pipelines (what's used by what)
- **Product (in `../src/`)** — `analyzer.py`, `suggestions.py` and `ranker.py`: take a video → rank
  moments → suggest clips. ("the regular miner that searches the DB for suggested clips")
- **Corpus (here in `scrapper/`)** — scrape → trace → verify → mine into `(X, y)`.

## Files here
| File | Role |
|---|---|
| `media_fingerprint.py` | **The hash functions.** `audio_landmarks` = Shazam-style **combinatorial hashing** (spectral peak *pairs* → hashes); visual pHash; transcript. |
| `shazam.py` | The **global index** (`LandmarkIndex`/`TranscriptIndex`) + `find_source` (corpus-wide lookup) + `trace_child` (narrow→confirm→edge). |
| `aligner.py` | `align_clip_to_source` = the **multi-signal confirmation** (fuses audio+visual+transcript by offset-agreement). Download helpers. |
| `twitch_connector.py` `youtube_scraper.py` `tiktok_scraper.py` | **Ingest** sources + children per platform. |
| `corpus.py` | **Orchestrator** — `process_creator` chains ingest → index → trace. (No hashing *in here*; it calls the modules above.) |
| `miner.py` | **Corpus miner** — verified edges → fingerprinted `(X, y)` training rows. |
| `verify_ui.py` | Human verify queue. Run: `cd scrapper && ../venv/bin/python -m uvicorn verify_ui:app --reload` |

## Where the combination hashing actually lives
`corpus.py` only orchestrates. The hashing is delegated:
```
corpus.process_creator
  └─ shazam.trace_child
       ├─ shazam.find_source  → media_fingerprint.audio_landmarks  ← the combinatorial peak-pair HASH
       │                       → LandmarkIndex (DB inverted index) + offset histogram
       └─ aligner.align_clip_to_source → media_fingerprint.match + fuse_signals  ← visual+transcript CONFIRM
```

## Running
Scripts/imports work from this folder (each file path-bootstraps `scrapper/` + `../src/`).
Run things with `cd scrapper && ../venv/bin/python ...`.
