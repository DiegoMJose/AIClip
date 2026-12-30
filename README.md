# AIClip

AIClip works on two problems in short-form video:

1. **Where did this clip come from?** Given a short clip from Twitch, YouTube or TikTok, find the original long video and the second it starts at, using the content itself rather than titles or links.
2. **Which moments are worth clipping?** Given a long video or stream, measure each moment (sound, motion, speech, faces, chat) and rank the best candidates.

The first part works and has been tested against known answers. The second runs from download to rendered clip, but its ranking model has not been trained yet. See [Status](#status-and-limitations).

## Results

The tracer was tested in August 2026 on 16 cases with known answers, searching an index of 44.2 million audio fingerprints from 447 sources.

| Test | Result |
|---|---|
| 15-second YouTube Short, source is a 6-hour Twitch stream | Found, 0.85 s off |
| Twitch clips to their own stream (5 clips) | 5 of 5, within 3 s |
| Straight re-uploads (3 clips) | 3 of 3, within 0.05 s |
| Compilation cut from 3 different videos | All 3 sources found, exact offsets |
| 4 cases that must not match, including a shared trending sound | No false match accepted |
| Audio replaced or muted (3 cases) | Failed: known frame-rate bug |

Several cases have more than one part, giving 19 checks: 13 passed, 2 partial, 3 failed, 1 not testable with the data available. The full method and failures are in the [validation report](scrapper/VALIDATION_REPORT_2026-08.md).

## How tracing works

```mermaid
flowchart LR
    A[Short clip] --> B[Cut into 30 s windows]
    B --> C[Audio fingerprints]
    C --> D[(PostgreSQL index)]
    D --> E[Candidate source and offset]
    E --> F[Confirm with audio, speech, motion, image]
    F --> G[Human check]
```

- **Fingerprint.** A spectrogram is reduced to its loudest local peaks. Each peak is paired with up to 8 later peaks, and `(frequency 1, frequency 2, time gap)` is packed into one integer. The same sound gives the same integers.
- **Search.** The clip's fingerprints are looked up across every indexed source. For each match, compute `source time - clip time`. Coincidences scatter; a true source piles up at one offset, and that offset is the answer.
- **Confirm.** Two unrelated videos can share a song, so sound alone is never enough. Without agreement from motion or image, confidence is capped at 0.45 and the match goes to a person.

This follows the approach published by Shazam (Wang, 2003), extended to clips built from several sources.

## How clip suggestion works

```mermaid
flowchart LR
    A[Video or stream] --> B[30 s windows: motion and sound]
    B --> C[Drop dead air]
    C --> D[Rank]
    D --> E[Speech, faces, pose, text, chat]
    E --> F[Approve]
    F --> G[Render with ffmpeg]
```

Cheap measurements run on every window and slow ones only on the shortlist, so multi-hour streams can be processed in 10-minute slices on a laptop. Each candidate becomes a 32-number description that a small PyTorch network will learn to rank. The training label is how a clip performed relative to that creator's usual clip, not raw views.

## Status and limitations

- **The ranker is untrained.** Clip suggestions are currently in arbitrary order. The training code has been checked on synthetic data only, and real labels are still being collected.
- **Motion matching is broken** when the clip and source have different frame rates. This causes the three failures above.
- **Few long streams are indexed:** 2 of 138 collected. A lookup takes 16 to 40 seconds at the current index size, so the index is being made smaller before it grows.
- **Vertical (9:16) output** is not built.

## Setup

Needs Python 3.13, ffmpeg, PostgreSQL 17 with [pgvector](https://github.com/pgvector/pgvector), and deno (used by yt-dlp for YouTube). Developed on macOS.

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt

createdb viral_clipper_dev
psql -d viral_clipper_dev -c "CREATE EXTENSION IF NOT EXISTS vector"
cd src && ../venv/bin/python -c "import database_models as d; d.create_tables(d.create_database_engine())"
```

Create a `.env` file in the project root:

```
TWITCH_ID=          # Twitch client ID
TWITCH_CLIENT=      # Twitch client secret
APIFY_API_KEY=      # TikTok data (paid)
ANTHROPIC_API_KEY=  # optional, caption drafts
```

## Running it

```bash
# From the project root: review uncertain matches at http://127.0.0.1:8000
venv/bin/python -m uvicorn scrapper.verify_ui:app

# From scrapper/: see the queue, index sources, trace clips
../venv/bin/python worker.py status
../venv/bin/python worker.py index --limit 5
../venv/bin/python worker.py trace --limit 5
```

Analyze a video from Python, run from `src/`:

```python
import os
from dotenv import load_dotenv
import database_models as dm
from analyzer import ProductionAnalyzer

load_dotenv("../.env")
db = dm.get_session(dm.create_database_engine())
analyzer = ProductionAnalyzer(db, {
    "TWITCH_ID": os.getenv("TWITCH_ID"),
    "TWITCH_SECRET": os.getenv("TWITCH_CLIENT"),
    "APIFY_API_KEY": os.getenv("APIFY_API_KEY"),
})
result = analyzer.analyze_video("VIDEO_URL")
```

## Where things are

| Path | What it does |
|---|---|
| `scrapper/media_fingerprint.py` | Audio fingerprints and motion curves |
| `scrapper/shazam.py` | Index, search and segment tracing |
| `scrapper/aligner.py` | Combines signals into one confidence score |
| `scrapper/worker.py` | Parallel job queue built on PostgreSQL row locks |
| `scrapper/miner.py` | Turns confirmed matches into training rows |
| `src/analyzer.py` | Runs the clip suggestion pipeline |
| `src/base_analyzer.py` | Motion and sound measurements |
| `src/fingerprint.py` | The numbers the ranker sees, and the training label |
| `src/suggestions.py` | Filters, scores and de-duplicates candidate moments |
| `src/ranker.py` | Ranking model and its training loop |
| `src/database_models.py` | Database schema (20 tables) |

Built by Diego Jose with AI coding assistance.
