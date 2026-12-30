"""
clipper.py — the "hands" of the Viral Clipper pipeline.

WHERE THIS SITS (senses vs judgment vs hands):
    OpenCV / librosa / Whisper -> senses   (measure)        base_analyzer / transcriber
    networks                   -> judgment (rank)           suggestions.py, ranker.py
    Clipper                    -> hands    (render)          THIS FILE

The Clipper takes a ranked suggestion's ABSOLUTE timestamps and produces a real
clip file. It does NOT analyze or score anything.

Key design — analysis is low-res, final clips are HIGH-res ("the stopgate"):
    Analysis downloads the source at low quality (cheap) and deletes it. The
    Clipper re-fetches ONLY the chosen [start, end] span at FULL quality from the
    original source on demand. So we never hoard full-quality sources; we pay for
    high quality only on the handful of clips a user actually accepts.

    - VOD:  fetch the span from the VOD URL at high quality.
    - Live: a live moment maps to the channel's auto-saved VOD after the stream
            ends (ad-free), so live clips also go through the VOD path. A kept
            local recording can instead be cut with cut_from_file.

v1 scope = CUT (produce the clip file). Format conversion (vertical/Shorts) and
caption burn-in are deferred (CLAUDE.md). We already capture Whisper word
timestamps, so captions slot in later without re-analyzing.
"""

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


class ClipError(Exception):
    """Raised when a clip can't be produced."""


class Clipper:
    def __init__(self,
                 output_dir: str = "./clips",
                 ffmpeg: str = "ffmpeg",
                 yt_dlp: str = "yt-dlp",
                 video_quality: str = "best[ext=mp4]/best"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ffmpeg = ffmpeg
        self.yt_dlp = yt_dlp
        self.video_quality = video_quality  # high quality for the FINAL clip

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------
    def cut_from_vod(self,
                     source_url: str,
                     start_time: float,
                     end_time: float,
                     output_path: Optional[Path] = None,
                     extra_headers: Optional[Dict[str, str]] = None,
                     timeout: int = 600) -> Path:
        """
        Fetch ONLY the [start_time, end_time] span from a VOD URL at full quality
        and write it as a clip. Uses yt-dlp --download-sections with
        --force-keyframes-at-cuts for a frame-accurate cut (re-encodes at the cut
        points). times are in SECONDS, absolute within the VOD.
        """
        start_time, end_time = self._validate_span(start_time, end_time)
        out = Path(output_path) if output_path else self._default_name(start_time, end_time)

        cmd = [
            self.yt_dlp,
            "--no-warnings",
            "-f", self.video_quality,
            "--download-sections", f"*{start_time}-{end_time}",
            "--force-keyframes-at-cuts",       # frame-accurate span boundaries
            "-o", str(out),
        ]
        for k, v in (extra_headers or {}).items():
            cmd += ["--add-header", f"{k}: {v}"]
        cmd.append(source_url)

        self._run(cmd, timeout=timeout, what="yt-dlp clip fetch")
        self._verify(out)
        print(f"Clip: {out.name} ({out.stat().st_size/1e6:.1f} MB, "
              f"{end_time - start_time:.0f}s)")
        return out

    def cut_from_file(self,
                      source_file: Path,
                      start_time: float,
                      end_time: float,
                      output_path: Optional[Path] = None,
                      timeout: int = 600) -> Path:
        """
        Cut a clip from a LOCAL source file with ffmpeg. Frame-accurate: input
        seek (fast) + re-encode from the seek point. `start_time`/`end_time` are
        seconds RELATIVE TO THE FILE (not the original VOD).
        """
        source_file = Path(source_file)
        if not source_file.exists():
            raise ClipError(f"source file not found: {source_file}")
        start_time, end_time = self._validate_span(start_time, end_time)
        out = Path(output_path) if output_path else self._default_name(start_time, end_time)

        cmd = [
            self.ffmpeg, "-y",
            "-ss", str(start_time),            # input seek (fast)
            "-i", str(source_file),
            "-t", str(end_time - start_time),
            "-c:v", "libx264", "-c:a", "aac",  # re-encode -> frame-accurate cut
            "-preset", "veryfast",
            "-movflags", "+faststart",         # web-friendly (moov at front)
            str(out),
        ]
        self._run(cmd, timeout=timeout, what="ffmpeg cut")
        self._verify(out)
        print(f"Clip: {out.name} ({out.stat().st_size/1e6:.1f} MB, "
              f"{end_time - start_time:.0f}s)")
        return out

    def clip_suggestion(self,
                        suggestion: Dict[str, Any],
                        source_url: Optional[str] = None,
                        source_file: Optional[Path] = None,
                        extra_headers: Optional[Dict[str, str]] = None,
                        output_path: Optional[Path] = None,
                        start_override: Optional[float] = None,
                        end_override: Optional[float] = None) -> Path:
        """
        Convenience: produce a clip from a ranked worklist suggestion.

        The suggestion's start_time/end_time are a STARTING point. A user can
        fine-tune the in/out points via start_override / end_override (e.g. extend
        to catch the build-up or trim dead air) — the cut is frame-accurate, so any
        adjusted boundary is honored exactly. Prefers cutting a local file if
        given; otherwise re-fetches the span from source_url (or the suggestion's
        own 'video_path'/'url').
        """
        start = float(start_override if start_override is not None else suggestion["start_time"])
        end = float(end_override if end_override is not None else suggestion["end_time"])
        url = source_url or suggestion.get("url") or suggestion.get("video_path")

        if source_file is not None:
            return self.cut_from_file(source_file, start, end, output_path)
        if url:
            return self.cut_from_vod(url, start, end, output_path, extra_headers)
        raise ClipError("no source_file or source_url to clip from")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _default_name(self, start: float, end: float) -> Path:
        return self.output_dir / f"clip_{int(start)}s_{int(end)}s.mp4"

    @staticmethod
    def _validate_span(start: float, end: float):
        start, end = float(start), float(end)
        if start < 0:
            start = 0.0
        if end <= start:
            raise ClipError(f"invalid span: start={start} end={end}")
        return start, end

    def _run(self, cmd: List[str], timeout: int, what: str):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ClipError(f"{what} timed out after {timeout}s")
        except FileNotFoundError as e:
            raise ClipError(f"{what} tool not found: {e}")
        if result.returncode != 0:
            tail = (result.stderr or "").strip().splitlines()[-3:]
            raise ClipError(f"{what} failed:\n" + "\n".join(tail))

    @staticmethod
    def _verify(out: Path):
        if not out.exists() or out.stat().st_size == 0:
            raise ClipError(f"output not created or empty: {out}")
