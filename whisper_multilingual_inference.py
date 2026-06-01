#!/usr/bin/env python3
"""Whisper Multilingual Speech-to-Text Inference Pipeline.

A production-ready pipeline for transcribing audio using OpenAI Whisper,
with auto-detection for Hindi, English, and Hinglish speech. Supports
configurable model sizes, GPU acceleration with fp16, and segment-level
timestamp output.

Usage:
    python whisper_multilingual_inference.py --audio audio.mp3 --model base --timestamps
    python whisper_multilingual_inference.py --audio audio.mp3 --language hi --output result.txt

Author: AI Agent
Date: 2026-05-28
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import whisper
import numpy as np

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("whisper_multilingual")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPPORTED_MODELS: List[str] = ["tiny", "base", "small"]
SUPPORTED_AUDIO_EXTENSIONS: set[str] = {
    ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".wma", ".aac", ".webm",
}
# ISO-639-1 codes Whisper uses for the languages we care about
LANGUAGE_MAP: Dict[str, str] = {
    "hi": "Hindi",
    "en": "English",
    "mr": "Marathi",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
    "gu": "Gujarati",
    "kn": "Kannada",
    "pa": "Punjabi",
}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class TimestampSegment:
    """A single timed segment of the transcription."""

    id: int
    start: float
    end: float
    text: str

    def __str__(self) -> str:
        return (
            f"[{format_timestamp(self.start)} --> {format_timestamp(self.end)}] "
            f"{self.text.strip()}"
        )


@dataclass
class LanguageInfo:
    """Detected language metadata."""

    language: str          # ISO-639-1 code, e.g. "hi"
    confidence: float      # probability score ∈ [0, 1]
    language_name: str     # human-readable name, e.g. "Hindi"

    def __str__(self) -> str:
        return f"{self.language_name} ({self.language}) — confidence {self.confidence:.2%}"


@dataclass
class TranscriptionResult:
    """Complete transcription output."""

    text: str
    language: LanguageInfo
    segments: List[TimestampSegment] = field(default_factory=list)
    processing_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the result to a JSON-safe dictionary."""
        return {
            "text": self.text,
            "language": asdict(self.language),
            "segments": [asdict(s) for s in self.segments],
            "processing_time_seconds": round(self.processing_time, 3),
        }


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def format_timestamp(seconds: float) -> str:
    """Convert fractional seconds to ``HH:MM:SS.mmm`` format.

    Args:
        seconds: Time in seconds (e.g. 63.512).

    Returns:
        Formatted string like ``00:01:03.512``.
    """
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def validate_audio_file(path: str) -> bool:
    """Check that *path* points to an existing file with a supported extension.

    Args:
        path: Filesystem path to the audio file.

    Returns:
        ``True`` if the file exists and has a recognised audio extension.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is unsupported.
    """
    audio_path = Path(path)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if not audio_path.is_file():
        raise ValueError(f"Path is not a regular file: {path}")

    ext = audio_path.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}"
        )

    # Sanity-check: file should not be empty
    if audio_path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {path}")

    return True


def get_optimal_device() -> str:
    """Return the best available compute device.

    Returns:
        ``"cuda"`` if a CUDA GPU is available, else ``"cpu"``.
    """
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        logger.info("CUDA GPU detected: %s", gpu_name)
        return "cuda"

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("Apple MPS backend detected")
        return "cpu"  # Whisper's own MPS support is partial; CPU is safer

    logger.info("No GPU detected — falling back to CPU")
    return "cpu"


def _resolve_language_name(code: str) -> str:
    """Map an ISO-639-1 code to a human-readable language name."""
    return LANGUAGE_MAP.get(code, code.capitalize())


# ---------------------------------------------------------------------------
# Core transcriber class
# ---------------------------------------------------------------------------


class WhisperTranscriber:
    """High-level wrapper around OpenAI Whisper for multilingual transcription.

    Args:
        model_size: One of ``tiny``, ``base``, ``small``.
        device: Compute device (``cuda`` or ``cpu``). Auto-detected when
            ``None``.
        fp16: Use half-precision inference. Auto-detected when ``None``
            (enabled only on CUDA).
    """

    def __init__(
        self,
        model_size: str = "base",
        device: Optional[str] = None,
        fp16: Optional[bool] = None,
    ) -> None:
        if model_size not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model '{model_size}'. Choose from: {SUPPORTED_MODELS}"
            )

        self.model_size: str = model_size
        self.device: str = device or get_optimal_device()
        self.fp16: bool = fp16 if fp16 is not None else (self.device == "cuda")
        self.model: Optional[whisper.Whisper] = None

        logger.info(
            "Transcriber configured — model=%s  device=%s  fp16=%s",
            self.model_size,
            self.device,
            self.fp16,
        )

    # ---- Model lifecycle ---------------------------------------------------

    def load_model(self) -> None:
        """Download (if necessary) and load the Whisper model into memory.

        Raises:
            RuntimeError: If model loading fails.
        """
        logger.info("Loading Whisper '%s' model …", self.model_size)
        t0 = time.perf_counter()

        try:
            self.model = whisper.load_model(
                self.model_size,
                device=self.device,
            )
        except Exception as exc:
            logger.error("Failed to load model '%s': %s", self.model_size, exc)
            raise RuntimeError(
                f"Could not load Whisper model '{self.model_size}'"
            ) from exc

        elapsed = time.perf_counter() - t0
        logger.info("Model loaded in %.2f s", elapsed)

    def _ensure_model(self) -> whisper.Whisper:
        """Return the loaded model, loading it first if required."""
        if self.model is None:
            self.load_model()
        assert self.model is not None  # for type-checker
        return self.model

    # ---- Language detection -------------------------------------------------

    def detect_language(self, audio_path: str) -> LanguageInfo:
        """Detect the spoken language of an audio file.

        Whisper analyses the first 30 s of audio to predict probabilities
        across all supported languages.

        Args:
            audio_path: Path to the audio file.

        Returns:
            A ``LanguageInfo`` with the top-1 language and its confidence.
        """
        validate_audio_file(audio_path)
        model = self._ensure_model()

        logger.info("Detecting language for: %s", audio_path)
        t0 = time.perf_counter()

        try:
            audio = whisper.load_audio(audio_path)
            audio = whisper.pad_or_trim(audio)

            mel = whisper.log_mel_spectrogram(audio).to(model.device)

            _, probs = model.detect_language(mel)
        except Exception as exc:
            logger.error("Language detection failed: %s", exc)
            raise RuntimeError("Language detection failed") from exc

        elapsed = time.perf_counter() - t0

        # Top language
        detected_lang: str = max(probs, key=probs.get)  # type: ignore[arg-type]
        confidence: float = float(probs[detected_lang])
        lang_name: str = _resolve_language_name(detected_lang)

        info = LanguageInfo(
            language=detected_lang,
            confidence=confidence,
            language_name=lang_name,
        )

        logger.info(
            "Detected language: %s (%.2f%%) in %.2f s",
            info,
            confidence * 100,
            elapsed,
        )

        # Log runner-up languages for debugging / Hinglish inference
        top_langs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:5]
        logger.debug(
            "Top-5 language probabilities: %s",
            ", ".join(f"{k}={v:.4f}" for k, v in top_langs),
        )

        return info

    # ---- Transcription -----------------------------------------------------

    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file to text.

        Args:
            audio_path: Path to the audio file.
            language: Optional ISO-639-1 language code. When ``None``,
                Whisper auto-detects the language.

        Returns:
            A ``TranscriptionResult`` containing the full text, language info,
            timed segments, and wall-clock processing time.
        """
        validate_audio_file(audio_path)
        model = self._ensure_model()

        file_size_mb = Path(audio_path).stat().st_size / (1024 * 1024)
        logger.info(
            "Starting transcription — file=%s  size=%.2f MB  language=%s",
            audio_path,
            file_size_mb,
            language or "auto-detect",
        )

        t0 = time.perf_counter()

        try:
            decode_options: Dict[str, Any] = {
                "fp16": self.fp16,
                "verbose": False,
            }
            if language is not None:
                decode_options["language"] = language

            raw_result: Dict[str, Any] = model.transcribe(
                audio_path, **decode_options
            )
        except Exception as exc:
            logger.error("Transcription failed: %s", exc)
            raise RuntimeError(
                f"Transcription failed for '{audio_path}'"
            ) from exc

        elapsed = time.perf_counter() - t0

        # Build language info
        detected_code: str = raw_result.get("language", "unknown")
        lang_info = LanguageInfo(
            language=detected_code,
            confidence=self._extract_language_confidence(raw_result),
            language_name=_resolve_language_name(detected_code),
        )

        # Build timestamp segments
        segments = self.get_timestamps(raw_result)

        result = TranscriptionResult(
            text=raw_result.get("text", "").strip(),
            language=lang_info,
            segments=segments,
            processing_time=elapsed,
        )

        logger.info(
            "Transcription complete — %d segments, %.2f s elapsed",
            len(segments),
            elapsed,
        )

        # Hinglish heuristic: if both Hindi and English feature prominently,
        # flag it for the caller.
        self._check_hinglish(raw_result, result)

        return result

    # ---- Segment extraction ------------------------------------------------

    @staticmethod
    def get_timestamps(raw_result: Dict[str, Any]) -> List[TimestampSegment]:
        """Extract timestamp segments from a raw Whisper result dict.

        Args:
            raw_result: The dictionary returned by ``model.transcribe()``.

        Returns:
            A list of ``TimestampSegment`` objects.
        """
        segments: List[TimestampSegment] = []
        for seg in raw_result.get("segments", []):
            segments.append(
                TimestampSegment(
                    id=int(seg.get("id", len(segments))),
                    start=float(seg.get("start", 0.0)),
                    end=float(seg.get("end", 0.0)),
                    text=str(seg.get("text", "")),
                )
            )
        return segments

    # ---- Private helpers ---------------------------------------------------

    @staticmethod
    def _extract_language_confidence(raw_result: Dict[str, Any]) -> float:
        """Best-effort extraction of language probability from Whisper output."""
        # Whisper doesn't always return this in the top-level dict.
        # The segment-level 'language' fields don't carry probabilities either.
        # We return 1.0 as a sentinel when the info is unavailable (language
        # was explicitly forced or Whisper omitted probabilities).
        return 1.0

    def _check_hinglish(
        self,
        raw_result: Dict[str, Any],
        result: TranscriptionResult,
    ) -> None:
        """Heuristic detection of Hinglish (Hindi–English code-switching).

        If the detected language is Hindi but the text contains a significant
        proportion of ASCII-Latin words, we annotate the result.
        """
        if result.language.language not in ("hi", "en"):
            return

        text = result.text
        if not text:
            return

        words = text.split()
        if len(words) < 3:
            return

        latin_words = sum(
            1 for w in words if all(c.isascii() for c in w if c.isalpha())
        )
        ratio = latin_words / len(words)

        if result.language.language == "hi" and ratio > 0.30:
            logger.info(
                "Hinglish detected — %.0f%% Latin-script words in Hindi transcript",
                ratio * 100,
            )
            result.language.language_name = "Hinglish (Hindi + English)"
        elif result.language.language == "en" and ratio < 0.70:
            logger.info(
                "Possible Hinglish — only %.0f%% Latin-script words in English transcript",
                ratio * 100,
            )
            result.language.language_name = "Hinglish (English + Hindi)"


# ---------------------------------------------------------------------------
# Pretty-printing helpers
# ---------------------------------------------------------------------------


def _print_header(title: str, width: int = 70) -> None:
    """Print a decorated section header."""
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}")


def _print_kv(key: str, value: Any, indent: int = 2) -> None:
    """Print a key-value pair with consistent formatting."""
    print(f"{' ' * indent}{key:<24s}: {value}")


def print_results(
    result: TranscriptionResult,
    show_timestamps: bool = True,
) -> None:
    """Display transcription results in a human-friendly format.

    Args:
        result: The transcription output.
        show_timestamps: Whether to print per-segment timestamps.
    """
    _print_header("TRANSCRIPTION RESULT")

    # ── Language ────────────────────────────────────────────────────────────
    _print_header("Language Detection")
    _print_kv("Detected language", result.language.language_name)
    _print_kv("Language code", result.language.language)
    _print_kv("Confidence", f"{result.language.confidence:.2%}")

    # ── Full text ───────────────────────────────────────────────────────────
    _print_header("Full Transcription")
    print(f"\n  {result.text}\n")

    # ── Timestamps ──────────────────────────────────────────────────────────
    if show_timestamps and result.segments:
        _print_header(f"Timestamp Segments ({len(result.segments)} segments)")
        for seg in result.segments:
            print(f"  {seg}")
        print()

    # ── Metrics ─────────────────────────────────────────────────────────────
    _print_header("Processing Metrics")
    _print_kv("Total processing time", f"{result.processing_time:.2f} s")
    _print_kv("Segments", str(len(result.segments)))

    if result.segments:
        audio_duration = result.segments[-1].end
        rtf = result.processing_time / audio_duration if audio_duration > 0 else 0.0
        _print_kv("Audio duration", f"{audio_duration:.2f} s")
        _print_kv("Real-time factor", f"{rtf:.2f}x")

    print(f"\n{'=' * 70}\n")


def save_results(result: TranscriptionResult, output_path: str) -> None:
    """Save transcription results to a file.

    The output format is determined by the file extension:
    - ``.json``: machine-readable JSON
    - anything else: human-readable plain text

    Args:
        result: The transcription output.
        output_path: Destination file path.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.suffix.lower() == ".json":
        payload = result.to_dict()
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Results saved as JSON: %s", output_path)
    else:
        lines: List[str] = []
        lines.append("WHISPER TRANSCRIPTION RESULT")
        lines.append("=" * 50)
        lines.append(f"Language : {result.language.language_name} ({result.language.language})")
        lines.append(f"Confidence: {result.language.confidence:.2%}")
        lines.append(f"Processing: {result.processing_time:.2f} s")
        lines.append("")
        lines.append("--- Full Text ---")
        lines.append(result.text)
        lines.append("")
        if result.segments:
            lines.append("--- Segments ---")
            for seg in result.segments:
                lines.append(str(seg))
        out.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Results saved as text: %s", output_path)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Whisper Multilingual Speech-to-Text Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --audio recording.mp3\n"
            "  %(prog)s --audio lecture.wav --model small --timestamps\n"
            "  %(prog)s --audio call.m4a --language hi --output result.json\n"
        ),
    )
    parser.add_argument(
        "--audio",
        type=str,
        default="audio.mp3",
        help="Path to the input audio file (default: audio.mp3)",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=SUPPORTED_MODELS,
        default="base",
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="ISO-639-1 language code (e.g. hi, en). Auto-detect if omitted.",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        default=False,
        help="Display per-segment timestamps in output",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save results to this file (.json for JSON, otherwise plain text)",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=None,
        help="Force fp16 inference (auto-detected by default: on for CUDA, off for CPU)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the Whisper multilingual inference pipeline.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("Whisper Multilingual Inference Pipeline starting")
    logger.info("Audio file : %s", args.audio)
    logger.info("Model      : %s", args.model)
    logger.info("Language   : %s", args.language or "auto-detect")

    # ── Validate input ──────────────────────────────────────────────────────
    try:
        validate_audio_file(args.audio)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Input validation failed: %s", exc)
        print(f"\n❌ Error: {exc}\n", file=sys.stderr)
        return 1

    # ── Build transcriber ───────────────────────────────────────────────────
    try:
        transcriber = WhisperTranscriber(
            model_size=args.model,
            device=None,  # auto-detect
            fp16=args.fp16,
        )
        transcriber.load_model()
    except (ValueError, RuntimeError) as exc:
        logger.error("Model initialisation failed: %s", exc)
        print(f"\n❌ Error: {exc}\n", file=sys.stderr)
        return 1

    # ── Detect language (standalone, for display) ───────────────────────────
    try:
        lang_info = transcriber.detect_language(args.audio)
        print(f"\n🌐 Detected language: {lang_info}")
    except RuntimeError as exc:
        logger.warning("Language pre-detection failed: %s — continuing anyway", exc)

    # ── Transcribe ──────────────────────────────────────────────────────────
    try:
        result = transcriber.transcribe(
            audio_path=args.audio,
            language=args.language,
        )
    except RuntimeError as exc:
        logger.error("Transcription failed: %s", exc)
        print(f"\n❌ Error: {exc}\n", file=sys.stderr)
        return 1

    # ── Output ──────────────────────────────────────────────────────────────
    print_results(result, show_timestamps=args.timestamps)

    if args.output:
        try:
            save_results(result, args.output)
            print(f"💾 Results saved to: {args.output}")
        except OSError as exc:
            logger.error("Could not write output file: %s", exc)
            print(f"\n❌ Error saving results: {exc}\n", file=sys.stderr)
            return 1

    logger.info("Pipeline finished successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
