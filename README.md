# Hindi AI Agent 🤖

A robust, multilingual conversational AI agent that listens in English, Hindi, or Hinglish, and intelligently responds **only in natural Hindi**. The project features a modern, ChatGPT-style web interface with integrated voice-to-text capabilities.

## Features ✨

* **Multilingual Input Support:** Speak or type in English, pure Hindi (Devanagari), or Hinglish (Romanized Hindi).
* **Hindi-Only Output Engine:** The AI is strictly prompted and constrained to reply entirely in Hindi, bridging language barriers seamlessly.
* **Integrated Voice Recognition:** Built-in microphone support powered by OpenAI's Whisper model (`tiny` by default for fast, low-latency transcription).
* **Local LLM Execution:** Powered by `TinyLlama-1.1B-Chat-v1.0` optimized for local inference (including Apple MPS backend and low VRAM mode).
* **Contextual Memory:** Maintains a conversation session history so the bot remembers the context of your chat.
* **Modern UI:** A clean, ChatGPT-inspired dark-mode interface built with Gradio, featuring a unified input bar, flat chat bubbles, and minimalist aesthetics.

---

## Project Structure 📁

The architecture is split into modular components for scalability:

* `app_ui.py`: The main frontend server running the Gradio web interface.
* `multilingual_voice_chatbot.py`: The orchestrator that ties the Whisper STT transcription and the TinyLlama LLM together.
* `multilingual_hindi_chatbot.py`: The core LLM logic managing the conversational session, language detection, and Hindi response generation.
* `whisper_multilingual_inference.py`: The speech-to-text processing pipeline using OpenAI's Whisper.
* `MULTILINGUAL_HINDI_CHATBOT_DOCUMENTATION.md`: In-depth developer documentation and architecture details.

---

## Installation & Setup 🚀

1. **Clone or download the repository** to your local machine.
2. **Create a Python Virtual Environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```
3. **Install Dependencies:**
   Make sure you have `pip` updated, then install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Ensure you have `ffmpeg` installed on your system for Whisper audio processing).*

---

## Usage 💬

To start the ChatGPT-style web application:

1. Activate your virtual environment.
2. Run the UI script:
   ```bash
   python app_ui.py
   ```
3. The terminal will display a local URL (usually `http://0.0.0.0:7860`). Open this in your web browser.
4. You can type your message in the prompt bar or use the **Audio** button to speak your message. The AI will process it and respond in Hindi.

---

## System Requirements 💻
* Python 3.9+
* A decent CPU (GPU/Apple Silicon MPS is highly recommended for faster LLM and Whisper inference).
* Internet connection (for the initial download of the HuggingFace models).
