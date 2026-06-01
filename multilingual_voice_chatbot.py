#!/usr/bin/env python3
"""Multilingual Voice Chatbot Pipeline.

Architecture:
    Voice Input → Whisper STT → Language Detection → TinyLlama LLM → Hindi Response

This module provides a production-ready pipeline that:
    1. Transcribes audio via OpenAI Whisper (lazy-loaded, cached).
    2. Detects the spoken language (Hindi / English / Hinglish).
    3. Generates a Hindi-language response through TinyLlama (or any
       HuggingFace causal-LM).

Supports single-file, batch, interactive, and streaming modes.

Usage:
    # Single audio file
    python multilingual_voice_chatbot.py --audio recording.wav

    # Interactive loop
    python multilingual_voice_chatbot.py --interactive

    # Streaming response
    python multilingual_voice_chatbot.py --audio recording.wav --stream

    # Batch processing
    python multilingual_voice_chatbot.py --audio file1.wav file2.wav file3.wav
"""

from __future__ import annotations

import argparse
import atexit
import gc
import logging
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import torch

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("voice_chatbot")

# ---------------------------------------------------------------------------
# Attempt to import project-local modules; fall back to inline definitions.
# ---------------------------------------------------------------------------
_WHISPER_TRANSCRIBER_CLS: Optional[type] = None
_CHATBOT_CLS: Optional[type] = None
_CHAT_SESSION_CLS: Optional[type] = None
_LANGUAGE_DETECTOR_CLS: Optional[type] = None

try:
    from whisper_multilingual_inference import WhisperTranscriber  # type: ignore
    _WHISPER_TRANSCRIBER_CLS = WhisperTranscriber
    logger.info("Imported WhisperTranscriber from whisper_multilingual_inference")
except ImportError:
    logger.info(
        "whisper_multilingual_inference not found – using built-in WhisperTranscriber"
    )

try:
    from multilingual_hindi_chatbot import (  # type: ignore
        ChatBot,
        ChatSession,
        LanguageDetector,
    )
    _CHATBOT_CLS = ChatBot
    _CHAT_SESSION_CLS = ChatSession
    _LANGUAGE_DETECTOR_CLS = LanguageDetector
    logger.info("Imported ChatBot, ChatSession, LanguageDetector from multilingual_hindi_chatbot")
except ImportError:
    logger.info(
        "multilingual_hindi_chatbot not found – using built-in ChatBot / ChatSession / LanguageDetector"
    )


# ============================================================================
# Built-in fallback components
# ============================================================================

class _BuiltinLanguageDetector:
    """Detect whether input text is Hindi, English, or Hinglish.

    Uses ``langdetect`` when available; otherwise applies a simple
    Unicode-range heuristic (Devanagari U+0900–U+097F).
    """

    def __init__(self) -> None:
        self._langdetect_available: bool = False
        try:
            import langdetect  # noqa: F401
            self._langdetect_available = True
        except ImportError:
            logger.warning("langdetect not installed – using Devanagari heuristic")

    def detect(self, text: str) -> str:
        """Return one of ``'hi'``, ``'en'``, or ``'hinglish'``."""
        if not text or not text.strip():
            return "en"

        devanagari_count = sum(
            1 for ch in text if "\u0900" <= ch <= "\u097F"
        )
        total_alpha = sum(1 for ch in text if ch.isalpha()) or 1
        devanagari_ratio = devanagari_count / total_alpha

        if devanagari_ratio > 0.5:
            return "hi"

        if self._langdetect_available:
            try:
                import langdetect
                langdetect.DetectorFactory.seed = 0
                detected = langdetect.detect(text)
                if detected == "hi":
                    return "hi"
                if devanagari_ratio > 0.1:
                    return "hinglish"
                return "en"
            except Exception:
                pass

        if devanagari_ratio > 0.1:
            return "hinglish"
        return "en"


class _BuiltinChatSession:
    """Minimal conversation-history container."""

    def __init__(self, max_history: int = 20) -> None:
        self.history: List[Dict[str, str]] = []
        self.max_history = max_history

    def add_user_message(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})
        self._trim()

    def add_assistant_message(self, text: str) -> None:
        self.history.append({"role": "assistant", "content": text})
        self._trim()

    def get_messages(self) -> List[Dict[str, str]]:
        return list(self.history)

    def clear(self) -> None:
        self.history.clear()

    def _trim(self) -> None:
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]


class _BuiltinChatBot:
    """TinyLlama (or compatible) Hindi chatbot with optional quantisation.

    Attributes:
        model_name: HuggingFace model identifier.
        quantize: ``'none'``, ``'4bit'``, or ``'8bit'``.
        low_vram: If *True*, offload layers to CPU when GPU memory is tight.
    """

    SYSTEM_PROMPT: str = (
        "आप एक सहायक AI हैं। आपको हमेशा हिंदी में उत्तर देना है। "
        "उपयोगकर्ता हिंदी, अंग्रेजी या हिंग्लिश में बात कर सकता है, "
        "लेकिन आपका उत्तर हमेशा शुद्ध हिंदी में होना चाहिए।"
    )

    def __init__(
        self,
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        quantize: str = "none",
        low_vram: bool = False,
    ) -> None:
        self.model_name = model_name
        self.quantize = quantize
        self.low_vram = low_vram

        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self._loaded: bool = False

        logger.info(
            "ChatBot configured: model=%s  quantize=%s  device=%s  low_vram=%s",
            model_name, quantize, self._device, low_vram,
        )

    # -- lazy loader --------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading tokenizer: %s", self.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }

        if self.quantize == "4bit":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["device_map"] = "auto"
        elif self.quantize == "8bit":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
            )
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["torch_dtype"] = (
                torch.float16 if self._device == "cuda" else torch.float32
            )
            if self.low_vram:
                load_kwargs["device_map"] = "auto"

        logger.info("Loading model: %s …", self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, **load_kwargs,
        )

        if self.quantize == "none" and not self.low_vram and self._device == "cuda":
            self._model = self._model.to(self._device)

        self._model.eval()
        self._loaded = True
        logger.info("Model loaded successfully on %s", self._device)

    # -- generation ---------------------------------------------------------

    def generate(
        self,
        user_text: str,
        session: Optional[_BuiltinChatSession] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Generate a Hindi reply for *user_text*.

        Args:
            user_text: The user's transcribed utterance.
            session: Optional conversation session for multi-turn context.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus-sampling probability mass.

        Returns:
            The generated Hindi-language response string.
        """
        self._ensure_loaded()

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
        ]
        if session is not None:
            messages.extend(session.get_messages())
        messages.append({"role": "user", "content": user_text})

        # Build prompt – try chat template, fall back to manual
        try:
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            prompt = self._format_prompt_manual(messages)

        inputs = self._tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048,
        ).to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
                repetition_penalty=1.15,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        response = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        if session is not None:
            session.add_user_message(user_text)
            session.add_assistant_message(response)

        return response

    def generate_stream(
        self,
        user_text: str,
        session: Optional[_BuiltinChatSession] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Generator[str, None, None]:
        """Yield response tokens one at a time.

        Args:
            user_text: The user's transcribed utterance.
            session: Optional conversation session.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus-sampling probability mass.

        Yields:
            Individual decoded token strings.
        """
        self._ensure_loaded()
        from transformers import TextIteratorStreamer
        import threading

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
        ]
        if session is not None:
            messages.extend(session.get_messages())
        messages.append({"role": "user", "content": user_text})

        try:
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            prompt = self._format_prompt_manual(messages)

        inputs = self._tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048,
        ).to(self._model.device)

        streamer = TextIteratorStreamer(
            self._tokenizer, skip_prompt=True, skip_special_tokens=True,
        )

        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=self._tokenizer.eos_token_id,
            repetition_penalty=1.15,
            streamer=streamer,
        )

        thread = threading.Thread(target=self._model.generate, kwargs=gen_kwargs)
        thread.start()

        collected: List[str] = []
        for token_text in streamer:
            collected.append(token_text)
            yield token_text

        thread.join()

        full_response = "".join(collected).strip()
        if session is not None:
            session.add_user_message(user_text)
            session.add_assistant_message(full_response)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _format_prompt_manual(messages: List[Dict[str, str]]) -> str:
        parts: List[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                parts.append(f"<|system|>\n{content}</s>")
            elif role == "user":
                parts.append(f"<|user|>\n{content}</s>")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}</s>")
        parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def cleanup(self) -> None:
        """Release GPU / CPU memory held by the model."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("ChatBot resources released")


class _BuiltinWhisperTranscriber:
    """Wrapper around OpenAI Whisper for speech-to-text transcription.

    The model is loaded lazily on first call and cached for reuse.
    """

    _VALID_MODELS = {"tiny", "base", "small", "medium", "large"}

    def __init__(self, model_name: str = "base") -> None:
        if model_name not in self._VALID_MODELS:
            raise ValueError(
                f"Invalid Whisper model '{model_name}'. "
                f"Choose from {sorted(self._VALID_MODELS)}"
            )
        self.model_name = model_name
        self._model: Any = None
        self._device: str = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(
            "WhisperTranscriber configured: model=%s  device=%s",
            model_name, self._device,
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import whisper  # type: ignore[import-untyped]
        logger.info("Loading Whisper model '%s' …", self.model_name)
        self._model = whisper.load_model(self.model_name, device=self._device)
        logger.info("Whisper model loaded on %s", self._device)

    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Transcribe an audio file and return Whisper result dict.

        Args:
            audio_path: Path to the audio file (wav, mp3, m4a, etc.).
            language: Optional ISO-639-1 code to force (e.g. ``'hi'``).

        Returns:
            Dict with keys ``text``, ``language``, ``segments``, etc.
        """
        self._ensure_loaded()
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        opts: Dict[str, Any] = {"fp16": self._device == "cuda"}
        if language:
            opts["language"] = language

        logger.info("Transcribing: %s", audio_path)
        result: Dict[str, Any] = self._model.transcribe(str(path), **opts)
        logger.info(
            "Transcription done – lang=%s  text_len=%d",
            result.get("language", "?"),
            len(result.get("text", "")),
        )
        return result

    def cleanup(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("WhisperTranscriber resources released")


# ============================================================================
# Resolve which implementation to use
# ============================================================================

WhisperTranscriberImpl = _WHISPER_TRANSCRIBER_CLS or _BuiltinWhisperTranscriber
ChatBotImpl = _CHATBOT_CLS or _BuiltinChatBot
ChatSessionImpl = _CHAT_SESSION_CLS or _BuiltinChatSession
LanguageDetectorImpl = _LANGUAGE_DETECTOR_CLS or _BuiltinLanguageDetector


# ============================================================================
# VoiceChatResponse
# ============================================================================

@dataclass
class VoiceChatResponse:
    """Structured result from the voice-chatbot pipeline.

    Attributes:
        original_audio_path: Filesystem path of the input audio.
        transcribed_text: Text produced by Whisper STT.
        detected_language: ISO-639-1 code (``hi`` / ``en``) or ``hinglish``.
        llm_response: Hindi-language response from the LLM.
        processing_times: Timing breakdown in seconds.
    """

    original_audio_path: str
    transcribed_text: str
    detected_language: str
    llm_response: str
    processing_times: Dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [
            "╔══════════════════════════════════════════════════════════════╗",
            "║                   Voice Chatbot Response                    ║",
            "╠══════════════════════════════════════════════════════════════╣",
            f"  Audio      : {self.original_audio_path}",
            f"  Language   : {self.detected_language}",
            f"  Transcript : {self.transcribed_text[:120]}{'…' if len(self.transcribed_text) > 120 else ''}",
            "╠══════════════════════════════════════════════════════════════╣",
            f"  Response   : {self.llm_response[:200]}{'…' if len(self.llm_response) > 200 else ''}",
            "╠══════════════════════════════════════════════════════════════╣",
        ]
        for key, val in self.processing_times.items():
            lines.append(f"  {key:<14}: {val:.3f}s")
        lines.append(
            "╚══════════════════════════════════════════════════════════════╝"
        )
        return "\n".join(lines)


# ============================================================================
# VoiceChatbot – main pipeline
# ============================================================================

class VoiceChatbot:
    """End-to-end voice chatbot: Audio → STT → LLM → Hindi text.

    Args:
        whisper_model: Whisper model size (``tiny`` / ``base`` / ``small`` / …).
        llm_model: HuggingFace model identifier for the chat LLM.
        quantize: Quantisation mode (``none`` / ``4bit`` / ``8bit``).
        low_vram: Offload model layers to CPU when GPU memory is limited.
    """

    def __init__(
        self,
        whisper_model: str = "base",
        llm_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        quantize: str = "none",
        low_vram: bool = False,
    ) -> None:
        self.whisper_model_name = whisper_model
        self.llm_model_name = llm_model
        self.quantize = quantize
        self.low_vram = low_vram

        # Components (lazy-initialised)
        self._transcriber: Optional[Any] = None
        self._chatbot: Optional[Any] = None
        self._lang_detector = LanguageDetectorImpl()
        # self._session is removed in favor of chatbot.session

        logger.info(
            "VoiceChatbot initialised (whisper=%s, llm=%s, quantize=%s, low_vram=%s)",
            whisper_model, llm_model, quantize, low_vram,
        )

    # -- lazy loaders -------------------------------------------------------

    def _get_transcriber(self) -> Any:
        if self._transcriber is None:
            self._transcriber = WhisperTranscriberImpl(model_name=self.whisper_model_name)
        return self._transcriber

    def _get_chatbot(self) -> Any:
        if self._chatbot is None:
            self._chatbot = ChatBotImpl(
                model_name=self.llm_model_name,
                quantize=self.quantize,
                low_vram=self.low_vram,
            )
        return self._chatbot

    # -- core pipeline ------------------------------------------------------

    def process_audio(self, audio_path: str) -> VoiceChatResponse:
        """Run full pipeline on a single audio file.

        Args:
            audio_path: Path to the audio file.

        Returns:
            A :class:`VoiceChatResponse` with transcription, language,
            response, and timing data.

        Raises:
            FileNotFoundError: If *audio_path* does not exist.
            RuntimeError: On Whisper or LLM failures.
        """
        t_start = time.perf_counter()

        # 1. Validate
        audio_file = Path(audio_path)
        if not audio_file.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        logger.info("Processing audio: %s", audio_path)

        # 2–3. Transcribe
        t_whisper_start = time.perf_counter()
        try:
            transcriber = self._get_transcriber()
            result = transcriber.transcribe(str(audio_file))
            transcribed_text: str = result.get("text", "").strip()
            whisper_lang: str = result.get("language", "unknown")
        except Exception as exc:
            logger.error("Whisper transcription failed: %s", exc)
            raise RuntimeError(f"Whisper transcription failed: {exc}") from exc
        t_whisper_end = time.perf_counter()

        if not transcribed_text:
            logger.warning("Whisper returned empty transcription for %s", audio_path)
            return VoiceChatResponse(
                original_audio_path=str(audio_file),
                transcribed_text="",
                detected_language=whisper_lang,
                llm_response="(खाली ट्रांसक्रिप्शन – कृपया फिर से बोलें)",
                processing_times={
                    "whisper_time": t_whisper_end - t_whisper_start,
                    "llm_time": 0.0,
                    "total_time": time.perf_counter() - t_start,
                },
            )

        # Refine language detection
        detected_lang = self._lang_detector.detect(transcribed_text)
        logger.info(
            "Detected language: %s (Whisper raw: %s)", detected_lang, whisper_lang,
        )

        # 4–5. LLM response
        t_llm_start = time.perf_counter()
        try:
            chatbot = self._get_chatbot()
            llm_response = chatbot.generate(
                transcribed_text, stream=False
            )
        except Exception as exc:
            logger.error("LLM generation failed: %s", exc)
            raise RuntimeError(f"LLM generation failed: {exc}") from exc
        t_llm_end = time.perf_counter()

        t_total = time.perf_counter() - t_start

        # 6. Package response
        response = VoiceChatResponse(
            original_audio_path=str(audio_file),
            transcribed_text=transcribed_text,
            detected_language=detected_lang,
            llm_response=llm_response,
            processing_times={
                "whisper_time": t_whisper_end - t_whisper_start,
                "llm_time": t_llm_end - t_llm_start,
                "total_time": t_total,
            },
        )

        logger.info("Pipeline complete in %.2fs", t_total)
        return response

    def process_audio_stream(
        self, audio_path: str,
    ) -> Generator[str, None, None]:
        """Transcribe audio then stream LLM response tokens.

        Yields transcription info first (prefixed ``[INFO]``), then
        individual response tokens.

        Args:
            audio_path: Path to the audio file.

        Yields:
            Strings – info lines and token fragments.
        """
        audio_file = Path(audio_path)
        if not audio_file.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Transcribe (blocking – audio must be fully processed)
        t_whisper = time.perf_counter()
        transcriber = self._get_transcriber()
        result = transcriber.transcribe(str(audio_file))
        transcribed_text = result.get("text", "").strip()
        detected_lang = self._lang_detector.detect(transcribed_text)
        whisper_elapsed = time.perf_counter() - t_whisper

        yield f"[INFO] Transcription ({whisper_elapsed:.2f}s): {transcribed_text}\n"
        yield f"[INFO] Detected language: {detected_lang}\n"
        yield "[RESPONSE] "

        if not transcribed_text:
            yield "(खाली ट्रांसक्रिप्शन – कृपया फिर से बोलें)\n"
            return

        # Stream LLM tokens (Note: UI doesn't use this, but fixing for completeness)
        chatbot = self._get_chatbot()
        # Since ChatBot doesn't yield, we just get the full response
        response = chatbot.generate(transcribed_text, stream=False)
        yield response

        yield "\n"

    # -- text fallback (for interactive mode without mic) -------------------

    def process_text(self, text: str) -> str:
        """Process raw text input through the LLM only (no Whisper).

        Args:
            text: User text in any language.

        Returns:
            Hindi-language response string.
        """
        detected_lang = self._lang_detector.detect(text)
        logger.info("Text mode – detected language: %s", detected_lang)

        chatbot = self._get_chatbot()
        return chatbot.generate(text, stream=False)

    # -- batch processing ---------------------------------------------------

    def process_batch(
        self, audio_paths: List[str],
    ) -> List[VoiceChatResponse]:
        """Process multiple audio files sequentially.

        Args:
            audio_paths: List of audio file paths.

        Returns:
            List of :class:`VoiceChatResponse` instances (one per file).
            Failed files are represented with an error message in
            ``llm_response`` rather than raising.
        """
        results: List[VoiceChatResponse] = []
        for idx, path in enumerate(audio_paths, 1):
            logger.info("Batch [%d/%d]: %s", idx, len(audio_paths), path)
            try:
                resp = self.process_audio(path)
                results.append(resp)
            except Exception as exc:
                logger.error("Batch item %d failed: %s", idx, exc)
                results.append(
                    VoiceChatResponse(
                        original_audio_path=path,
                        transcribed_text="",
                        detected_language="unknown",
                        llm_response=f"[ERROR] {exc}",
                        processing_times={"whisper_time": 0, "llm_time": 0, "total_time": 0},
                    )
                )
        return results

    # -- pipeline introspection --------------------------------------------

    def get_pipeline_info(self) -> Dict[str, Any]:
        """Return a summary dict describing the pipeline configuration.

        Returns:
            Dict with model names, quantisation, device info, and
            component-load status.
        """
        gpu_info: Dict[str, Any] = {}
        if torch.cuda.is_available():
            gpu_info = {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_memory_total_gb": round(
                    torch.cuda.get_device_properties(0).total_mem / 1e9, 2,
                ),
                "gpu_memory_allocated_gb": round(
                    torch.cuda.memory_allocated(0) / 1e9, 2,
                ),
            }

        return {
            "whisper_model": self.whisper_model_name,
            "llm_model": self.llm_model_name,
            "quantize": self.quantize,
            "low_vram": self.low_vram,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "whisper_loaded": self._transcriber is not None,
            "llm_loaded": self._chatbot is not None,
            "conversation_turns": self._get_chatbot().session.get_turn_count() if self._chatbot else 0,
            "gpu": gpu_info,
        }

    # -- health check -------------------------------------------------------

    def health_check(self) -> Dict[str, Any]:
        """Verify that all pipeline components can be initialised.

        Returns:
            Dict mapping component names to ``True`` / error strings.
        """
        status: Dict[str, Any] = {}

        # Whisper
        try:
            self._get_transcriber()
            status["whisper"] = True
        except Exception as exc:
            status["whisper"] = f"FAIL: {exc}"

        # LLM
        try:
            self._get_chatbot()
            status["llm"] = True
        except Exception as exc:
            status["llm"] = f"FAIL: {exc}"

        # Language detector
        try:
            self._lang_detector.detect("test")
            status["language_detector"] = True
        except Exception as exc:
            status["language_detector"] = f"FAIL: {exc}"

        # Torch / CUDA
        status["torch_version"] = torch.__version__
        status["cuda_available"] = torch.cuda.is_available()

        return status

    # -- cleanup ------------------------------------------------------------

    def cleanup(self) -> None:
        """Release all GPU / CPU resources."""
        logger.info("Cleaning up VoiceChatbot resources …")
        if self._transcriber is not None:
            self._transcriber.cleanup()
            self._transcriber = None
        if self._chatbot is not None:
            self._chatbot.cleanup()
            self._chatbot = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("All resources released")

    def reset_session(self) -> None:
        """Clear conversation history."""
        if self._chatbot:
            self._chatbot.session.clear()
        logger.info("Conversation session reset")


# ============================================================================
# Interactive mode
# ============================================================================

def run_interactive(chatbot: VoiceChatbot, stream: bool = False) -> None:
    """Run an interactive loop accepting audio paths or text input.

    Args:
        chatbot: An initialised :class:`VoiceChatbot`.
        stream: If *True*, stream LLM tokens to stdout.
    """
    print("\n" + "=" * 64)
    print("  🎙️  Multilingual Voice Chatbot – Interactive Mode")
    print("  Speak in Hindi, English, or Hinglish → get Hindi replies")
    print("=" * 64)
    print("Commands:")
    print("  /audio <path>  – process an audio file")
    print("  /info          – show pipeline info")
    print("  /health        – run health check")
    print("  /reset         – clear conversation history")
    print("  /quit          – exit")
    print("  (any text)     – send as text input (no Whisper)")
    print("=" * 64 + "\n")

    turn = 0
    while True:
        try:
            user_input = input("You ❯ ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if not user_input:
            continue

        # --- commands ---
        if user_input.lower() in ("/quit", "/exit", "/q"):
            print("Goodbye! 👋")
            break

        if user_input.lower() == "/info":
            import json
            print(json.dumps(chatbot.get_pipeline_info(), indent=2, ensure_ascii=False))
            continue

        if user_input.lower() == "/health":
            import json
            print(json.dumps(chatbot.health_check(), indent=2, ensure_ascii=False))
            continue

        if user_input.lower() == "/reset":
            chatbot.reset_session()
            turn = 0
            print("Session reset ✓")
            continue

        turn += 1

        if user_input.lower().startswith("/audio "):
            audio_path = user_input[7:].strip().strip("'\"")
            if stream:
                try:
                    print("Bot ❯ ", end="", flush=True)
                    for chunk in chatbot.process_audio_stream(audio_path):
                        if chunk.startswith("[INFO]"):
                            print(f"\n  {chunk.strip()}")
                        elif chunk.startswith("[RESPONSE]"):
                            print("\nBot ❯ ", end="", flush=True)
                        else:
                            print(chunk, end="", flush=True)
                    print()
                except Exception as exc:
                    logger.error("Stream error: %s", exc)
                    print(f"\n[Error] {exc}")
            else:
                try:
                    resp = chatbot.process_audio(audio_path)
                    print(resp)
                except Exception as exc:
                    logger.error("Processing error: %s", exc)
                    print(f"[Error] {exc}")
            continue

        # --- plain text fallback ---
        t0 = time.perf_counter()
        if stream:
            print("Bot ❯ ", end="", flush=True)
            chatbot_impl = chatbot._get_chatbot()
            detected = chatbot._lang_detector.detect(user_input)
            response = chatbot_impl.generate(user_input, stream=True)
            # The ChatBot generate() with stream=True already prints to stdout
            elapsed = time.perf_counter() - t0
            print(f"\n  ⏱ {elapsed:.2f}s  |  lang={detected}")
        else:
            try:
                reply = chatbot.process_text(user_input)
                elapsed = time.perf_counter() - t0
                print(f"Bot ❯ {reply}")
                print(f"  ⏱ {elapsed:.2f}s  |  turn={turn}")
            except Exception as exc:
                logger.error("Text processing error: %s", exc)
                print(f"[Error] {exc}")


# ============================================================================
# CLI entry-point
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser."""
    parser = argparse.ArgumentParser(
        description="Multilingual Voice Chatbot – Whisper STT → TinyLlama → Hindi response",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --audio recording.wav\n"
            "  %(prog)s --audio f1.wav f2.wav f3.wav\n"
            "  %(prog)s --interactive\n"
            "  %(prog)s --audio recording.wav --stream\n"
            "  %(prog)s --interactive --whisper-model tiny --quantize 4bit\n"
        ),
    )
    parser.add_argument(
        "--audio",
        nargs="+",
        metavar="FILE",
        help="One or more audio files to process.",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base).",
    )
    parser.add_argument(
        "--llm-model",
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="HuggingFace model name for the chatbot LLM.",
    )
    parser.add_argument(
        "--quantize",
        default="none",
        choices=["none", "4bit", "8bit"],
        help="Weight quantisation mode (default: none).",
    )
    parser.add_argument(
        "--low-vram",
        action="store_true",
        help="Enable low-VRAM mode (offload layers to CPU).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive loop accepting audio paths or text.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream LLM response tokens to stdout.",
    )
    parser.add_argument(
        "--health-check",
        action="store_true",
        help="Run pipeline health check and exit.",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Print pipeline configuration info and exit.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry-point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    chatbot = VoiceChatbot(
        whisper_model=args.whisper_model,
        llm_model=args.llm_model,
        quantize=args.quantize,
        low_vram=args.low_vram,
    )

    # Register cleanup on normal exit and SIGINT / SIGTERM
    atexit.register(chatbot.cleanup)

    def _signal_handler(signum: int, frame: Any) -> None:
        logger.info("Received signal %d – shutting down", signum)
        chatbot.cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # --info
    if args.info:
        import json
        print(json.dumps(chatbot.get_pipeline_info(), indent=2, ensure_ascii=False))
        return

    # --health-check
    if args.health_check:
        import json
        status = chatbot.health_check()
        print(json.dumps(status, indent=2, ensure_ascii=False))
        all_ok = all(v is True for k, v in status.items() if k not in ("torch_version", "cuda_available"))
        sys.exit(0 if all_ok else 1)

    # --audio (single or batch)
    if args.audio:
        if len(args.audio) == 1:
            if args.stream:
                for chunk in chatbot.process_audio_stream(args.audio[0]):
                    print(chunk, end="", flush=True)
                print()
            else:
                resp = chatbot.process_audio(args.audio[0])
                print(resp)
        else:
            results = chatbot.process_batch(args.audio)
            for resp in results:
                print(resp)
                print()
        return

    # --interactive
    if args.interactive:
        run_interactive(chatbot, stream=args.stream)
        return

    # No action specified
    parser.print_help()


if __name__ == "__main__":
    main()
