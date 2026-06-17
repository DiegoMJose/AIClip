"""
transcriber.py — the "words" sense for the Viral Clipper pipeline.

WHERE THIS SITS (senses vs judgment vs hands):
    OpenCV  -> sees motion/brightness/color/edges   (low-level visual stats)
    librosa -> hears energy/loudness/frequency       (low-level audio stats)
    Whisper -> reads the ACTUAL WORDS                 (semantic content)   <-- this file
    nets    -> judge / rank                           (deeplearning.py)
    clipper -> render                                 (later)

Whisper is a FROZEN, pre-trained model (OpenAI trained it; we never train it).
It is a sensor: audio in, text out. The only learning in this project is our own
nets in deeplearning.py.

COST CONTROL — the three-tier funnel (cheapest -> most expensive):
    1. librosa + ranking (already done upstream): pick the top candidate windows
       so we never transcribe the whole VOD ("cheap-filter-first").
    2. VAD (Silero, built into faster-whisper via vad_filter=True): on each
       candidate, find the actual speech-seconds and skip dead air / music /
       wordless hype. This is what makes "loud but no words" nearly free.
    3. Whisper: transcribe ONLY the speech-seconds VAD confirmed.

So per-VOD transcription cost scales with ACTUAL SPEECH DURATION inside the
shortlist, not with video length. That is the property that keeps it cheap to run.

This module is standalone (NOT in base_analyzer) on purpose:
    - the Whisper model is heavy; loaded ONCE here, not 3x across platform analyzers
    - it runs at a different stage (after ranking, on the shortlist)
    - it is reused by both the ranker and (later) the clipper's caption burn-in
"""

import io
from typing import Any, Dict, List, Optional

import numpy as np
import librosa

# Whisper's native sample rate. faster-whisper expects 16 kHz mono float32 when
# handed a raw numpy array, so we load/resample everything to this.
WHISPER_SR = 16000


class Transcriber:
    """
    Wraps faster-whisper + Silero VAD into a single, reusable "words" sensor.

    The model is loaded LAZILY: constructing a Transcriber is cheap (it only
    stores config); the heavy weight-load happens on the first real transcribe
    call. That keeps imports/instantiation fast and pays the cost only if/when
    we actually transcribe something.
    """

    def __init__(self,
                 model_size: str = "base",
                 device: str = "cpu",
                 compute_type: str = "int8",
                 language: Optional[str] = "en",
                 beam_size: int = 1,
                 use_vad: bool = True):
        # Config only — NO model load here (see _ensure_model).
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type      # int8 = quantized = ~4x cheaper math
        self.language = language               # None => auto-detect (slower)
        self.beam_size = beam_size            # 1 = greedy = fastest
        # VAD (Silero, via onnxruntime) is the cheap speech gate. It's an
        # optimization, not a requirement: if onnxruntime can't load (e.g. a
        # wheel built for a newer macOS), we fall back to no-VAD transcription.
        # Cheap-filter-first (transcribe only the ranked shortlist) still bounds
        # cost without it.
        self.use_vad = use_vad
        self._model = None                     # populated lazily

    # ------------------------------------------------------------------
    # Model loading (lazy)
    # ------------------------------------------------------------------
    def _ensure_model(self):
        """Load the faster-whisper model on first use. Heavy: weights -> RAM."""
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise ImportError(
                "faster-whisper is not installed. Install it into the project "
                "venv with:  pip install faster-whisper"
            ) from e

        print(f"Loading Whisper model: {self.model_size} "
              f"({self.device}, {self.compute_type})...")
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        print("Whisper model loaded.")

    def _transcribe_with_vad_fallback(self, audio: np.ndarray):
        """
        Run model.transcribe with VAD if enabled, falling back to no-VAD if the
        VAD backend (onnxruntime) can't load. The fallback is sticky (we disable
        VAD for the rest of this Transcriber's life) so we only pay the failed
        attempt once.
        """
        common = dict(
            language=self.language,
            beam_size=self.beam_size,
            word_timestamps=True,       # <-- per-word times for clipper/captions
        )
        if self.use_vad:
            try:
                return self._model.transcribe(audio, vad_filter=True, **common)
            except Exception as e:
                print(f"   ⚠️  VAD unavailable ({type(e).__name__}); "
                      f"falling back to no-VAD transcription.")
                self.use_vad = False     # stop retrying VAD this session
        return self._model.transcribe(audio, vad_filter=False, **common)

    # ------------------------------------------------------------------
    # Single-window transcription (VAD + Whisper)
    # ------------------------------------------------------------------
    def transcribe_window(self,
                          audio: np.ndarray,
                          sr: int = WHISPER_SR,
                          start_offset: float = 0.0) -> Dict[str, Any]:
        """
        Transcribe one window's audio slice.

        VAD (vad_filter=True) runs first and removes non-speech, so a window that
        is loud-but-wordless costs almost nothing. Word timestamps are returned
        and OFFSET by start_offset so they are ABSOLUTE seconds in the VOD
        (our format-independent timestamp rule — survives re-encoding).

        Args:
            audio:        1-D float waveform for this window
            sr:           sample rate of `audio` (resampled to 16 kHz if needed)
            start_offset: the window's absolute start time in the VOD (seconds)

        Returns:
            speech-feature dict (see extract_speech_features) plus 'words' and
            'segments'. Empty/has_speech=False if VAD found no speech.
        """
        self._ensure_model()

        # faster-whisper wants 16 kHz mono float32 for a raw array.
        if sr != WHISPER_SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=WHISPER_SR)
        audio = np.ascontiguousarray(audio, dtype=np.float32)

        segments_gen, info = self._transcribe_with_vad_fallback(audio)

        words: List[Dict[str, Any]] = []
        segments: List[Dict[str, Any]] = []
        logprobs: List[float] = []

        # NOTE: faster-whisper returns a GENERATOR; iterating runs the decode.
        for seg in segments_gen:
            segments.append({
                "start": float(seg.start) + start_offset,
                "end": float(seg.end) + start_offset,
                "text": seg.text.strip(),
            })
            if seg.avg_logprob is not None:
                logprobs.append(float(seg.avg_logprob))
            for w in (seg.words or []):
                words.append({
                    "word": w.word.strip(),
                    "start": float(w.start) + start_offset,
                    "end": float(w.end) + start_offset,
                    "probability": float(w.probability),
                })

        return self.extract_speech_features(words, segments, logprobs)

    # ------------------------------------------------------------------
    # Cheap-filter-first orchestration
    # ------------------------------------------------------------------
    def transcribe_candidates(self,
                              suggestions: List[Dict[str, Any]],
                              audio_bytesio: io.BytesIO) -> List[Dict[str, Any]]:
        """
        Transcribe ONLY the shortlisted candidate windows (cheap-filter-first).

        Loads the full audio ONCE (at 16 kHz mono), then slices each suggestion's
        [start_time, end_time) span and transcribes it. Attaches the resulting
        transcript + speech features under suggestion['transcript'] and mutates
        the suggestions in place (also returns them).

        Args:
            suggestions:   ranked windows from ClipSuggestionEngine.rank_windows;
                           each must have 'start_time' and 'end_time' (seconds).
            audio_bytesio: the SAME audio used for analysis (from
                           extract_audio_to_bytesio).
        """
        if not suggestions:
            return suggestions

        # Load once at Whisper's native rate; rewind first in case it was read.
        audio_bytesio.seek(0)
        y, _ = librosa.load(audio_bytesio, sr=WHISPER_SR, mono=True)

        for s in suggestions:
            start = float(s.get("start_time", 0.0))
            end = float(s.get("end_time", 0.0))
            i0 = max(0, int(start * WHISPER_SR))
            i1 = min(len(y), int(end * WHISPER_SR))

            if i1 - i0 < WHISPER_SR // 2:  # < 0.5s of audio -> nothing to read
                s["transcript"] = self.extract_speech_features([], [], [])
                continue

            s["transcript"] = self.transcribe_window(
                y[i0:i1], sr=WHISPER_SR, start_offset=start
            )

        return suggestions

    # ------------------------------------------------------------------
    # Feature extraction (numeric signal the ML can use later)
    # ------------------------------------------------------------------
    @staticmethod
    def extract_speech_features(words: List[Dict[str, Any]],
                                segments: List[Dict[str, Any]],
                                logprobs: Optional[List[float]] = None
                                ) -> Dict[str, Any]:
        """
        Turn raw transcript into numeric features + text + word timestamps.

        Numeric features are candidates for the net input at Step 5 (training);
        until then they enrich ranking heuristically. The text feeds title/caption
        generation, and 'words' feeds the clipper's caption alignment.
        """
        text = " ".join(s["text"] for s in segments).strip()
        word_count = len(words)

        # Speech duration = sum of segment spans VAD actually kept (not window len).
        speech_duration = sum(max(0.0, s["end"] - s["start"]) for s in segments)
        words_per_second = (word_count / speech_duration) if speech_duration > 0 else 0.0

        unique_words = {w["word"].lower() for w in words if w["word"]}
        unique_word_ratio = (len(unique_words) / word_count) if word_count else 0.0

        # avg_logprob is roughly log-probability; map to a 0-1 confidence.
        if logprobs:
            avg_logprob = float(np.mean(logprobs))
            avg_confidence = float(np.exp(avg_logprob))  # exp(logprob) in (0,1]
        else:
            avg_confidence = 0.0

        return {
            "has_speech": word_count > 0,
            "transcript": text,
            "word_count": word_count,
            "speech_duration": float(speech_duration),
            "words_per_second": float(words_per_second),
            "question_count": text.count("?"),
            "exclamation_count": text.count("!"),
            "unique_word_ratio": float(unique_word_ratio),
            "avg_confidence": avg_confidence,
            "words": words,        # [{word, start, end, probability}] absolute secs
            "segments": segments,  # [{start, end, text}] absolute secs
        }
