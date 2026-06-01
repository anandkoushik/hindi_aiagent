#!/usr/bin/env python3
"""Multilingual Hindi AI Chatbot — Production-Ready Implementation.

A conversational AI assistant that understands English, Hindi, and Hinglish
input but **always** responds in Hindi (Devanagari script). Built on top of
HuggingFace Transformers with support for quantized inference, streaming
token generation, emotion-aware prompting, and session-based chat memory.

Default backbone: TinyLlama/TinyLlama-1.1B-Chat-v1.0

Usage examples::

    # Basic run (auto-detects GPU)
    python multilingual_hindi_chatbot.py

    # 4-bit quantized inference on low-VRAM GPU
    python multilingual_hindi_chatbot.py --quantize 4bit --low-vram

    # Custom model with longer context memory
    python multilingual_hindi_chatbot.py --model-name "meta-llama/Llama-2-7b-chat-hf" --max-history 20

Author : Koushik
Created: 2026-05-28
"""

from __future__ import annotations

import argparse
import logging
import re
import signal
import sys
import textwrap
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Generator, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TextIteratorStreamer,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("hindi_chatbot")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_MAX_HISTORY: int = 10

SYSTEM_PROMPT: str = textwrap.dedent("""\
    आप एक बुद्धिमान हिंदी AI सहायक हैं। आप अंग्रेज़ी, हिंदी और हिंग्लिश (रोमन लिपि में हिंदी) तीनों भाषाओं को समझ सकते हैं।

    नियम:
    1. आपको हमेशा केवल हिंदी (देवनागरी लिपि) में उत्तर देना है।
    2. कभी भी अंग्रेज़ी में उत्तर न दें, जब तक कि उपयोगकर्ता स्पष्ट रूप से न कहे।
    3. हिंग्लिश इनपुट को समझें और हिंदी में जवाब दें।
    4. उत्तर स्पष्ट, सहायक और प्राकृतिक हिंदी में हों।
    5. तकनीकी शब्दों का हिंदी में अनुवाद करें जहाँ संभव हो।
""")

# Common Hinglish tokens — romanised Hindi words frequently seen in casual chat.
_HINGLISH_MARKERS: set[str] = {
    "kya", "hai", "ho", "hum", "tum", "mujhe", "kaise", "kahan", "kyun",
    "aur", "nahi", "haan", "accha", "theek", "kaisa", "kab", "yeh", "woh",
    "mera", "tera", "uska", "iska", "sabko", "bhai", "yaar", "baat",
    "samajh", "batao", "bolo", "karo", "dekho", "suno", "chalo", "raha",
    "rahe", "rahi", "kar", "bol", "padh", "likh", "soch", "matlab",
    "abhi", "bahut", "thoda", "zyada", "pehle", "baad", "sab", "kuch",
    "mein", "main", "ko", "se", "ke", "ki", "ka", "pe", "par", "tak",
    "wala", "wali", "wale", "ji", "sahab", "madam", "dost", "namaste",
}

# Devanagari Unicode block range (U+0900 – U+097F).
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# ---------------------------------------------------------------------------
# Enums & Data Classes
# ---------------------------------------------------------------------------


class Language(Enum):
    """Detected language of user input."""

    HINDI = auto()
    ENGLISH = auto()
    HINGLISH = auto()


class Sentiment(Enum):
    """Coarse sentiment bucket used for emotion-aware prompting."""

    POSITIVE = auto()
    NEGATIVE = auto()
    NEUTRAL = auto()
    CURIOUS = auto()


@dataclass
class ChatMessage:
    """A single turn in the conversation."""

    role: str          # "user" or "assistant"
    content: str
    language: Language = Language.HINDI
    sentiment: Sentiment = Sentiment.NEUTRAL
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Language Detection
# ---------------------------------------------------------------------------


class LanguageDetector:
    """Heuristic language detector for English / Hindi / Hinglish.

    Examples::

        >>> det = LanguageDetector()
        >>> det.detect("tum kya kar rahe ho")
        <Language.HINGLISH: 3>
        >>> det.detect("Explain AI")
        <Language.ENGLISH: 2>
        >>> det.detect("भारत की राजधानी क्या है")
        <Language.HINDI: 1>
    """

    def __init__(self, hinglish_markers: set[str] | None = None) -> None:
        self._markers: set[str] = hinglish_markers or _HINGLISH_MARKERS

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, text: str) -> Language:
        """Return the detected :class:`Language` for *text*.

        The algorithm uses three signals:
        1. Presence of Devanagari characters → Hindi.
        2. Ratio of known Hinglish tokens among ASCII words → Hinglish.
        3. Fallback → English.
        """
        if not text or not text.strip():
            return Language.HINDI  # safe default

        devanagari_chars: int = len(_DEVANAGARI_RE.findall(text))
        if devanagari_chars > 0:
            # If ≥30 % of non-space characters are Devanagari, call it Hindi.
            non_space: int = len(text.replace(" ", ""))
            if non_space > 0 and (devanagari_chars / non_space) >= 0.30:
                logger.debug("Detected language: Hindi (Devanagari ratio=%.2f)", devanagari_chars / non_space)
                return Language.HINDI

        # Tokenise ASCII portion and check for Hinglish markers.
        ascii_words: list[str] = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
        if ascii_words:
            hinglish_count: int = sum(1 for w in ascii_words if w in self._markers)
            ratio: float = hinglish_count / len(ascii_words)
            if ratio >= 0.25:
                logger.debug(
                    "Detected language: Hinglish (marker ratio=%.2f, markers=%d/%d)",
                    ratio, hinglish_count, len(ascii_words),
                )
                return Language.HINGLISH

        logger.debug("Detected language: English (fallback)")
        return Language.ENGLISH

    @staticmethod
    def detect_sentiment(text: str) -> Sentiment:
        """Very lightweight keyword-based sentiment detection.

        This is intentionally simple.  For production workloads, swap in a
        proper sentiment classifier (e.g. ``cardiffnlp/twitter-roberta-base-sentiment``).
        """
        lower: str = text.lower()
        positive_kw = {"thanks", "great", "awesome", "good", "love", "happy",
                       "dhanyavaad", "shukriya", "accha", "badiya", "khush",
                       "धन्यवाद", "शुक्रिया", "अच्छा", "बढ़िया", "खुश"}
        negative_kw = {"bad", "worst", "hate", "angry", "sad", "problem", "issue",
                       "bura", "ganda", "pareshaan", "gussa", "dukhi",
                       "बुरा", "गंदा", "परेशान", "गुस्सा", "दुखी"}
        curious_kw  = {"kya", "kaise", "kyun", "kahan", "kab", "how", "what",
                       "why", "where", "when", "explain", "tell",
                       "क्या", "कैसे", "क्यों", "कहाँ", "कब"}

        tokens: set[str] = set(re.findall(r"\w+", lower))
        if tokens & curious_kw:
            return Sentiment.CURIOUS
        if tokens & negative_kw:
            return Sentiment.NEGATIVE
        if tokens & positive_kw:
            return Sentiment.POSITIVE
        return Sentiment.NEUTRAL


# ---------------------------------------------------------------------------
# Chat Session (Conversational Memory)
# ---------------------------------------------------------------------------


class ChatSession:
    """Maintains per-session conversational memory with a sliding window.

    Args:
        max_history: Maximum number of user+assistant turn *pairs* to keep.
            Older turns are evicted FIFO to stay within context budget.
    """

    def __init__(self, max_history: int = DEFAULT_MAX_HISTORY) -> None:
        self.max_history: int = max_history
        self.history: list[ChatMessage] = []
        self._session_start: float = time.time()
        logger.info("ChatSession created (max_history=%d)", max_history)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def add_user_message(
        self,
        content: str,
        language: Language = Language.HINDI,
        sentiment: Sentiment = Sentiment.NEUTRAL,
    ) -> None:
        """Append a user message and enforce the sliding window."""
        self.history.append(
            ChatMessage(role="user", content=content, language=language, sentiment=sentiment)
        )
        self._trim()

    def add_assistant_message(self, content: str) -> None:
        """Append an assistant response."""
        self.history.append(ChatMessage(role="assistant", content=content))
        self._trim()

    def build_prompt(self, system_prompt: str) -> str:
        """Render the full prompt including system instruction + history.

        Uses the ``### यूज़र:`` / ``### असिस्टेंट:`` turn format.
        """
        parts: list[str] = [f"### सिस्टम:\n{system_prompt}\n"]

        for msg in self.history:
            if msg.role == "user":
                parts.append(f"### यूज़र:\n{msg.content}\n")
            else:
                parts.append(f"### असिस्टेंट:\n{msg.content}\n")

        # Leave the assistant header open for the model to continue.
        parts.append("### असिस्टेंट:\n")
        return "\n".join(parts)

    def get_turn_count(self) -> int:
        """Return the total number of messages in history."""
        return len(self.history)

    def clear(self) -> None:
        """Wipe all history (useful on /reset commands)."""
        self.history.clear()
        logger.info("Chat history cleared")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _trim(self) -> None:
        """Evict oldest turns when history exceeds *max_history* pairs."""
        max_messages: int = self.max_history * 2  # each pair = user + assistant
        if len(self.history) > max_messages:
            overflow: int = len(self.history) - max_messages
            self.history = self.history[overflow:]
            logger.debug("Trimmed %d oldest messages from history", overflow)


# ---------------------------------------------------------------------------
# ChatBot (Model Loading + Inference)
# ---------------------------------------------------------------------------


class ChatBot:
    """HuggingFace-backed Hindi chatbot with streaming generation.

    Args:
        model_name: HuggingFace model identifier.
        quantize: ``"4bit"``, ``"8bit"``, or ``"none"``.
        low_vram: If *True*, enables ``low_cpu_mem_usage`` and conservative
            ``max_memory`` mapping so the model fits on ≤6 GB VRAM GPUs.
        max_history: How many turn-pairs to keep in the sliding window.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        quantize: str = "none",
        low_vram: bool = False,
        max_history: int = DEFAULT_MAX_HISTORY,
    ) -> None:
        self.model_name: str = model_name
        self.quantize: str = quantize.lower()
        self.low_vram: bool = low_vram

        self.device: torch.device = self._detect_device()
        self.tokenizer: PreTrainedTokenizerBase = self._load_tokenizer()
        self.model: PreTrainedModel = self._load_model()

        self.session: ChatSession = ChatSession(max_history=max_history)
        self.language_detector: LanguageDetector = LanguageDetector()

        logger.info(
            "ChatBot initialised — model=%s  device=%s  quantize=%s  low_vram=%s",
            model_name, self.device, self.quantize, low_vram,
        )

    # ------------------------------------------------------------------
    # Device detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_device() -> torch.device:
        """Auto-detect the best available accelerator."""
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            logger.info("CUDA GPU detected: %s", torch.cuda.get_device_name(0))
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
            logger.info("Apple MPS backend detected")
        else:
            dev = torch.device("cpu")
            logger.info("No GPU detected — running on CPU")
        return dev

    # ------------------------------------------------------------------
    # Tokenizer & model loading
    # ------------------------------------------------------------------

    def _load_tokenizer(self) -> PreTrainedTokenizerBase:
        """Load the tokenizer from HuggingFace Hub."""
        logger.info("Loading tokenizer: %s", self.model_name)
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        # Ensure a pad token exists (many causal-LM tokenizers lack one).
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.debug("Set pad_token = eos_token (%s)", tokenizer.eos_token)
        return tokenizer

    def _load_model(self) -> PreTrainedModel:
        """Load the causal-LM, optionally quantized.

        Quantization requires the ``bitsandbytes`` package::

            pip install bitsandbytes>=0.41.0
        """
        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
        }

        # ----- Quantization config -----
        if self.quantize == "4bit":
            logger.info("Applying 4-bit quantization (QLoRA-style)")
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = "auto"
        elif self.quantize == "8bit":
            logger.info("Applying 8-bit quantization")
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            kwargs["device_map"] = "auto"
        else:
            # Full precision / fp16
            if self.device.type == "cuda":
                kwargs["torch_dtype"] = torch.float16
                kwargs["device_map"] = "auto"
                logger.info("Using fp16 on CUDA with device_map='auto'")
            elif self.device.type == "mps":
                kwargs["torch_dtype"] = torch.float32
                logger.info("Using fp32 on MPS to avoid NaN errors")
            else:
                kwargs["torch_dtype"] = torch.float32
                logger.info("Using fp32 on CPU")

        # ----- Low-VRAM mode -----
        if self.low_vram:
            kwargs["low_cpu_mem_usage"] = True
            if "device_map" not in kwargs:
                kwargs["device_map"] = "auto"
            logger.info("Low-VRAM mode enabled")

        logger.info("Loading model: %s", self.model_name)
        model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

        # Move to device only when device_map was NOT used (it handles placement itself).
        if "device_map" not in kwargs:
            model = model.to(self.device)

        model.eval()
        logger.info("Model loaded successfully (params=%.1fM)", sum(p.numel() for p in model.parameters()) / 1e6)
        return model

    # ------------------------------------------------------------------
    # Emotion-aware system prompt augmentation
    # ------------------------------------------------------------------

    @staticmethod
    def _emotion_augment(base_prompt: str, sentiment: Sentiment, language: Language) -> str:
        """Prepend an emotion/language hint to the system prompt.

        This lets the model adjust its tone without losing the core rules.
        """
        hints: list[str] = []

        # Sentiment hints
        sentiment_map: dict[Sentiment, str] = {
            Sentiment.POSITIVE: "उपयोगकर्ता खुश और सकारात्मक मूड में हैं। गर्मजोशी से जवाब दें।",
            Sentiment.NEGATIVE: "उपयोगकर्ता परेशान या नकारात्मक मूड में हैं। सहानुभूति और धैर्य से जवाब दें।",
            Sentiment.CURIOUS: "उपयोगकर्ता जिज्ञासु हैं और कुछ जानना चाहते हैं। विस्तृत और शिक्षाप्रद उत्तर दें।",
            Sentiment.NEUTRAL: "",
        }
        hint = sentiment_map.get(sentiment, "")
        if hint:
            hints.append(hint)

        # Language-routing hint
        lang_map: dict[Language, str] = {
            Language.ENGLISH: "उपयोगकर्ता ने अंग्रेज़ी में पूछा है। कृपया हिंदी (देवनागरी) में उत्तर दें।",
            Language.HINGLISH: "उपयोगकर्ता ने हिंग्लिश (रोमन लिपि में हिंदी) में पूछा है। कृपया हिंदी (देवनागरी) में उत्तर दें।",
            Language.HINDI: "",
        }
        lhint = lang_map.get(language, "")
        if lhint:
            hints.append(lhint)

        if hints:
            augmentation = "\n".join(hints)
            return f"{base_prompt}\n\n{augmentation}"
        return base_prompt

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    def generate(
        self,
        user_input: str,
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 200,
        stream: bool = True,
    ) -> str:
        """Process *user_input* and return the assistant's Hindi response.

        When *stream* is True the tokens are printed to stdout one-by-one
        for a typewriter effect; the full response is still returned.

        Args:
            user_input: Raw user text (English / Hindi / Hinglish).
            temperature: Sampling temperature.
            top_p: Nucleus sampling probability mass.
            max_new_tokens: Maximum tokens to generate.
            stream: Enable streaming token output.

        Returns:
            The complete assistant response string.
        """
        # 1. Detect language & sentiment
        language: Language = self.language_detector.detect(user_input)
        sentiment: Sentiment = LanguageDetector.detect_sentiment(user_input)
        logger.info("Input analysis — lang=%s  sentiment=%s", language.name, sentiment.name)

        # 2. Store user turn
        self.session.add_user_message(user_input, language=language, sentiment=sentiment)

        # 3. Build emotion-aware prompt
        augmented_system: str = self._emotion_augment(SYSTEM_PROMPT, sentiment, language)
        prompt: str = self.session.build_prompt(augmented_system)
        logger.debug("Prompt length: %d chars", len(prompt))

        # 4. Tokenise
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        input_ids = inputs["input_ids"].to(self.model.device)
        attention_mask = inputs["attention_mask"].to(self.model.device)

        # 5. Generate (with optional streaming)
        response_text: str
        if stream:
            response_text = self._generate_streaming(
                input_ids, attention_mask, temperature, top_p, max_new_tokens
            )
        else:
            response_text = self._generate_batch(
                input_ids, attention_mask, temperature, top_p, max_new_tokens
            )

        # 6. Store assistant turn
        self.session.add_assistant_message(response_text)
        return response_text

    def _generate_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
    ) -> str:
        """Standard (non-streaming) generation."""
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=50,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )
        # Decode only the new tokens.
        new_tokens = output_ids[0, input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _generate_streaming(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
    ) -> str:
        """Streaming generation — prints tokens as they arrive."""
        import threading

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": 50,
            "do_sample": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "repetition_penalty": 1.1,
            "streamer": streamer,
        }

        # Run generation on a background thread so we can iterate tokens.
        thread = threading.Thread(target=self._threaded_generate, args=(gen_kwargs,))
        thread.start()

        collected: list[str] = []
        for token_text in streamer:
            print(token_text, end="", flush=True)
            collected.append(token_text)

        thread.join()
        print()  # newline after streaming
        return "".join(collected).strip()

    def _threaded_generate(self, gen_kwargs: dict[str, Any]) -> None:
        """Wrapper executed in a background thread for streaming."""
        try:
            with torch.no_grad():
                self.model.generate(**gen_kwargs)
        except Exception:
            logger.exception("Error during threaded generation")

    # ------------------------------------------------------------------
    # RAG Integration Placeholder
    # ------------------------------------------------------------------

    def retrieve_context(self, query: str) -> Optional[str]:
        """Retrieve relevant context documents for *query*.

        .. note::
            **RAG Integration Placeholder**

            To enable Retrieval-Augmented Generation, implement this method
            with a vector-store lookup.  Typical integration steps:

            1. **Index documents** — chunk your knowledge base and embed with
               a multilingual encoder (e.g. ``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2``).
            2. **Store embeddings** — use FAISS, Chroma, Qdrant, or Pinecone.
            3. **At query time** — embed the user query, retrieve top-k chunks,
               and prepend them to the system prompt as ``### संदर्भ:`` blocks.
            4. **Post-process** — strip irrelevant chunks and deduplicate.

            Example skeleton::

                from langchain.vectorstores import FAISS
                from langchain.embeddings import HuggingFaceEmbeddings

                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/...")
                vectorstore = FAISS.load_local("my_index", embeddings)

                def retrieve_context(self, query: str) -> Optional[str]:
                    docs = vectorstore.similarity_search(query, k=3)
                    return "\\n".join(d.page_content for d in docs)

        Args:
            query: The user's natural-language question.

        Returns:
            ``None`` (placeholder).  Return a string of context when implemented.
        """
        logger.debug("RAG retrieve_context called (placeholder) — query=%s", query[:60])
        return None

    # ------------------------------------------------------------------
    # Future TTS Placeholder
    # ------------------------------------------------------------------

    @staticmethod
    def text_to_speech(text: str, output_path: str = "response.wav") -> Optional[str]:
        """Convert *text* to speech audio and save to *output_path*.

        .. note::
            **TTS Placeholder**

            To add Hindi text-to-speech support, integrate one of:

            * **gTTS** (Google TTS) — simple, no GPU needed::

                  from gtts import gTTS
                  tts = gTTS(text=text, lang="hi")
                  tts.save(output_path)

            * **Coqui TTS / XTTS v2** — higher quality, supports voice cloning::

                  from TTS.api import TTS
                  tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
                  tts.tts_to_file(text=text, language="hi", file_path=output_path)

            * **Bark (Suno)** — expressive, multilingual neural codec model.

        Args:
            text: Hindi text to synthesise.
            output_path: Where to write the ``.wav`` file.

        Returns:
            ``None`` (placeholder).  Return *output_path* when implemented.
        """
        logger.debug("TTS text_to_speech called (placeholder) — text=%s", text[:40])
        return None

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def reset_session(self) -> None:
        """Clear conversation history and start fresh."""
        self.session.clear()
        logger.info("Session reset")


# ---------------------------------------------------------------------------
# Multilingual Routing Logic
# ---------------------------------------------------------------------------


def route_multilingual_input(
    user_input: str,
    detector: LanguageDetector,
) -> dict[str, Any]:
    """Analyse user input and return a routing metadata dict.

    This can be extended with language-specific pre-processing pipelines
    (e.g. Hinglish→Hindi transliteration before sending to the model).

    Returns:
        A dict with keys ``language``, ``sentiment``, ``preprocessed_text``,
        and ``needs_transliteration``.
    """
    language: Language = detector.detect(user_input)
    sentiment: Sentiment = LanguageDetector.detect_sentiment(user_input)

    needs_translit: bool = language == Language.HINGLISH
    preprocessed: str = user_input  # hook for a transliterator

    if needs_translit:
        # TODO: Plug in a Hinglish→Devanagari transliterator here.
        #       E.g. ``ai4bharat/IndicXlit`` or ``google/transliterate``.
        logger.debug("Hinglish detected — transliteration hook available")

    return {
        "language": language,
        "sentiment": sentiment,
        "preprocessed_text": preprocessed,
        "needs_transliteration": needs_translit,
    }


# ---------------------------------------------------------------------------
# Terminal UI
# ---------------------------------------------------------------------------

_BANNER: str = r"""
╔══════════════════════════════════════════════════════════════╗
║           🙏  हिंदी AI सहायक — Hindi AI Assistant  🙏       ║
║                                                              ║
║   भाषाएँ: हिंदी • English • Hinglish                         ║
║   बॉट हमेशा हिंदी (देवनागरी) में जवाब देगा                    ║
║                                                              ║
║   Commands:  /reset  — नई बातचीत शुरू करें                    ║
║              /quit   — बाहर निकलें                            ║
╚══════════════════════════════════════════════════════════════╝
"""

_EXIT_COMMANDS: set[str] = {"quit", "exit", "/quit", "/exit", "bye", "बाय", "अलविदा"}


def _print_separator() -> None:
    """Print a thin horizontal rule."""
    print("─" * 62)


def interactive_loop(bot: ChatBot) -> None:
    """Run the interactive terminal REPL.

    Handles ``Ctrl+C`` and ``Ctrl+D`` gracefully, as well as ``/reset``
    and ``/quit`` meta-commands.
    """
    print(_BANNER)
    _print_separator()

    while True:
        try:
            user_input: str = input("\n🧑 आप (You): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n🙏 धन्यवाद! फिर मिलेंगे। (Goodbye!)")
            break

        if not user_input:
            continue

        # Meta-commands
        if user_input.lower() in _EXIT_COMMANDS:
            print("\n🙏 धन्यवाद! फिर मिलेंगे। (Goodbye!)")
            break

        if user_input.lower() in {"/reset", "reset"}:
            bot.reset_session()
            print("🔄 बातचीत रीसेट हो गई। नई बातचीत शुरू करें!\n")
            continue

        # Route and respond
        routing = route_multilingual_input(user_input, bot.language_detector)
        logger.info(
            "Routing — lang=%s  sentiment=%s  translit=%s",
            routing["language"].name,
            routing["sentiment"].name,
            routing["needs_transliteration"],
        )

        _print_separator()
        print("🤖 असिस्टेंट: ", end="", flush=True)

        try:
            response: str = bot.generate(user_input, stream=True)
        except Exception:
            logger.exception("Generation failed")
            print("\n⚠️  उत्तर बनाने में त्रुटि हुई। कृपया पुनः प्रयास करें।")
            continue

        _print_separator()
        turn_count: int = bot.session.get_turn_count()
        print(f"  📊 संवाद: {turn_count} संदेश | भाषा: {routing['language'].name}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="🙏 Multilingual Hindi AI Chatbot — हिंदी AI सहायक",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python multilingual_hindi_chatbot.py
              python multilingual_hindi_chatbot.py --quantize 4bit --low-vram
              python multilingual_hindi_chatbot.py --model-name "meta-llama/Llama-2-7b-chat-hf" --max-history 20
        """),
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL,
        help=f"HuggingFace model identifier (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--max-history",
        type=int,
        default=DEFAULT_MAX_HISTORY,
        help=f"Max conversation turn-pairs to keep in memory (default: {DEFAULT_MAX_HISTORY})",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        choices=["4bit", "8bit", "none"],
        default="none",
        help="Quantization mode — requires bitsandbytes (default: none)",
    )
    parser.add_argument(
        "--low-vram",
        action="store_true",
        default=False,
        help="Enable low-VRAM inference mode for GPUs with ≤6 GB memory",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        default=False,
        help="Disable streaming token output (print full response at once)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging",
    )
    return parser.parse_args()


def main() -> None:
    """Application entry point."""
    args: argparse.Namespace = parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug logging enabled")

    # Graceful SIGINT / SIGTERM handling
    def _signal_handler(signum: int, frame: Any) -> None:
        print("\n\n🙏 धन्यवाद! फिर मिलेंगे। (Goodbye!)")
        sys.exit(0)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # Initialise chatbot
    logger.info("=" * 60)
    logger.info("Starting Hindi AI Chatbot")
    logger.info("  Model       : %s", args.model_name)
    logger.info("  Quantization: %s", args.quantize)
    logger.info("  Low-VRAM    : %s", args.low_vram)
    logger.info("  Max History : %d", args.max_history)
    logger.info("=" * 60)

    try:
        bot = ChatBot(
            model_name=args.model_name,
            quantize=args.quantize,
            low_vram=args.low_vram,
            max_history=args.max_history,
        )
    except Exception:
        logger.exception("Failed to initialise ChatBot — is the model name correct?")
        sys.exit(1)

    # Enter interactive loop
    interactive_loop(bot)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
