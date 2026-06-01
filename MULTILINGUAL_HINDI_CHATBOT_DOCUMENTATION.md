# 🤖 Multilingual Hindi AI Chatbot — Documentation

## 1. Architecture Overview

The Multilingual Hindi AI Chatbot is a modular, production-ready conversational AI system designed to process text and speech in English, Hindi, and Hinglish, while consistently responding in Hindi.

### System Architecture

```
User Input (Audio/Text)
       │
       ▼
┌─────────────────────────┐
│     Input Manager       │
│ - Text Normalization    │
│ - Audio Validation      │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Whisper STT Pipeline   │ (Only for audio input)
│ - Language Detection    │
│ - Speech-to-Text        │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Language & Context     │
│ - Hinglish Detection    │
│ - Conversation Memory   │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  TinyLlama LLM Engine   │
│ - System Prompting      │
│ - Hindi Generation      │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│     Output Manager      │
│ - Terminal Streaming    │
│ - TTS Hook (Future)     │
└─────────────────────────┘
```

### Modular Design Philosophy
The system is split into independent modules:
- `multilingual_hindi_chatbot.py`: Core LLM logic, conversation state, and text processing.
- `whisper_multilingual_inference.py`: Audio processing and speech recognition.
- `multilingual_voice_chatbot.py`: Orchestration layer combining STT and LLM.

## 2. Whisper + LLM Pipeline

### Whisper STT
The system uses OpenAI's Whisper model (configurable sizes: tiny, base, small) to transcribe incoming audio. It automatically detects the spoken language (English, Hindi, etc.) and provides timestamped segments.

### TinyLlama LLM
The transcribed text is passed to a fine-tuned or strongly prompted TinyLlama (1.1B parameters) model. The model is lightweight, making it suitable for fast inference on consumer hardware, while still capable of understanding complex conversational context.

### Latency Considerations
- Whisper transcription typically takes < 1 second for short phrases on GPU.
- TinyLlama generates text rapidly (often > 30 tokens/second on modern GPUs).
- To further reduce latency, streaming is supported to display text as it's generated.

## 3. Multilingual Input Support

The system handles three primary input modes seamlessly:

1. **English**: "What is machine learning?"
2. **Hindi (Devanagari)**: "मशीन लर्निंग क्या है?"
3. **Hinglish (Roman Hindi)**: "Machine learning kya hai?"

### Language Detection Mechanism
The `langdetect` library, combined with custom heuristics, determines the input language. This detection is logged and can be used to route requests to specialized models in the future.

## 4. Hindi-Only Response System

### System Prompt Design
The core of the Hindi-only behavior is enforced via a robust system prompt:

```text
आप एक बुद्धिमान हिंदी AI सहायक हैं। आप अंग्रेज़ी, हिंदी और हिंग्लिश (रोमन लिपि में हिंदी) तीनों भाषाओं को समझ सकते हैं।

नियम:
1. आपको हमेशा केवल हिंदी (देवनागरी लिपि) में उत्तर देना है।
2. कभी भी अंग्रेज़ी में उत्तर न दें, जब तक कि उपयोगकर्ता स्पष्ट रूप से न कहे।
3. हिंग्लिश इनपुट को समझें और हिंदी में जवाब दें।
4. उत्तर स्पष्ट, सहायक और प्राकृतिक हिंदी में हों।
5. तकनीकी शब्दों का हिंदी में अनुवाद करें जहाँ संभव हो।
```

### Enforcement
This prompt is prepended to every conversation. Even if the user explicitly asks a question in English, the model's primary instruction overrides the input language, forcing a Hindi translation/response.

## 5. Hinglish Handling

**Hinglish** is the blending of Hindi vocabulary with English words, written in the Latin script.

### Detection & Understanding
The LLM inherently understands Hinglish due to its pre-training corpus. When the system detects high English character usage but Hindi sentence structure (e.g., "tum kaise ho"), it correctly maps the semantic meaning and generates the equivalent Devanagari output ("तुम कैसे हो?").

## 6. GPU Optimization

| Feature | Description |
|---------|-------------|
| **CUDA Auto-detection** | Automatically uses `cuda` if available, falling back to `cpu` or `mps`. |
| **FP16 Inference** | Uses 16-bit floating-point precision for 2x memory reduction and speedup. |
| **Quantization** | Supports 8-bit and 4-bit loading via `bitsandbytes` to run on GPUs with <4GB VRAM. |
| **Low VRAM Mode** | Forces aggressive garbage collection and optimal memory mapping. |

## 7. Future Scalability

- **RAG Integration**: Placeholders exist for FAISS/ChromaDB to allow the bot to answer questions over custom documents.
- **TTS Integration**: Can be extended with `gTTS` or `pyttsx3` for spoken responses.
- **API Deployment**: The modular classes can be easily wrapped in a FastAPI or Flask app.
- **Dockerization**: A `Dockerfile` can wrap the `requirements.txt` for containerized deployment.

## 8. Unique AI Features

- **Conversational Memory**: Maintains the last N turns of the chat for context-aware follow-ups.
- **Emotion-Aware Prompting**: Future extension hook to adjust tone based on user sentiment.
- **Streaming Responses**: Token-by-token output for a natural chat experience.

## 9. Folder Structure

```
hindi_aiagent/
├── multilingual_hindi_chatbot.py         # Core LLM text chatbot logic
├── whisper_multilingual_inference.py     # Whisper STT pipeline
├── multilingual_voice_chatbot.py         # Unified voice-to-text-to-LLM app
├── MULTILINGUAL_HINDI_CHATBOT_DOCUMENTATION.md # This documentation
└── requirements.txt                      # Project dependencies
```

## 10. How to Run Inference

### 1. Text Chatbot
```bash
python multilingual_hindi_chatbot.py --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --quantize 8bit
```

### 2. Whisper STT standalone
```bash
python whisper_multilingual_inference.py --audio sample.mp3 --model base --timestamps
```

### 3. Voice Chatbot
```bash
python multilingual_voice_chatbot.py --interactive --whisper-model base --quantize 8bit
```

## 11. How to Train Models

When fine-tuning your own models for this pipeline, format your data as follows:

```text
### यूज़र:
क्या तुम मेरी मदद कर सकते हो?
### असिस्टेंट:
हाँ, बिल्कुल! मैं आपकी किस प्रकार मदद कर सकता हूँ?
```

This format ensures the model learns the specific user/assistant turn structure in Hindi.

## 12. Dependencies

Requires Python 3.8+. Install via:
```bash
pip install -r requirements.txt
```

Key packages:
- `torch`, `transformers`, `accelerate`
- `openai-whisper`
- `bitsandbytes`

## 13. Production Recommendations

- **Logging**: Currently outputs to stdout. In production, route logs to a file or aggregation service (e.g., ELK stack).
- **Error Handling**: Wraps API and model calls in try/except blocks to prevent crashes on malformed audio or memory limits.
- **Monitoring**: Track inference time, audio duration, and VRAM usage.

## 14. Troubleshooting

- **CUDA Out of Memory**: Use `--quantize 4bit` or `--low_vram`.
- **Whisper Hallucinations**: Ensure audio is clean and not pure silence.
- **BitsAndBytes Errors**: Ensure you are on a compatible OS (Linux/Windows) with proper CUDA toolkit installed. On Mac, quantization via BNB is currently limited.
