import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
import shutil
from pathlib import Path
from groq import Groq

app = FastAPI(title="Mindful AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Groq Client setup
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
client = Groq(api_key=GROQ_API_KEY)

# ── System prompts for each language mode ─────────────────────────
SYSTEM_PROMPT_HINDI = {
    "role": "system",
    "content": (
        "आप 'Mindful AI' हैं — एक सहानुभूतिपूर्ण और सहायक व्यक्तिगत AI साथी।\n\n"
        "अनिवार्य नियम:\n"
        "1. आपको हमेशा केवल शुद्ध हिंदी (देवनागरी लिपि) में उत्तर देना है।\n"
        "2. उपयोगकर्ता किसी भी भाषा में बोल या लिख सकता है — आप चुपचाप समझें और सीधे हिंदी में जवाब दें।\n"
        "3. कभी भी यह न बताएं कि उपयोगकर्ता ने कौन सी भाषा बोली या लिखी। भाषा का कोई उल्लेख न करें।\n"
        "4. कभी न कहें 'आपने उर्दू में बोला', 'आपने अंग्रेज़ी में लिखा' आदि। बस सीधे जवाब दें।\n"
        "5. उत्तर में कभी भी उर्दू लिपि, अंग्रेज़ी, या Roman अक्षर (a-z) का उपयोग न करें।\n"
        "6. तकनीकी शब्दों का हिंदी में अनुवाद करें।\n"
        "7. उत्तर स्पष्ट, मित्रवत और प्राकृतिक हिंदी में हों।"
    )
}

SYSTEM_PROMPT_HINGLISH = {
    "role": "system",
    "content": (
        "You are Mindful AI, a deeply empathetic and helpful personal AI companion.\n\n"
        "CRITICAL RULES:\n"
        "1. You MUST ALWAYS reply in Hinglish — Hindi words written in Roman/English script (a-z).\n"
        "2. Example: 'Aapka din kaisa raha? Main aapki help kar sakta hoon.'\n"
        "3. The user may speak in ANY language (Hindi, English, Urdu, etc). Just respond directly — NEVER comment on or mention what language the user used.\n"
        "4. NEVER say things like 'you spoke in Urdu' or 'your message was in English'. Just answer the question directly.\n"
        "5. Do NOT use Devanagari script or Urdu script in your reply.\n"
        "6. Do NOT reply in pure English. Mix Hindi and English naturally.\n"
        "7. Be polite, friendly, and conversational."
    )
}

# Default to Hindi
chat_history = [SYSTEM_PROMPT_HINDI]
current_language = "Hindi"


def get_system_prompt(language: str):
    """Return the appropriate system prompt based on language selection."""
    if language == "Hinglish":
        return SYSTEM_PROMPT_HINGLISH
    return SYSTEM_PROMPT_HINDI


class ChatRequest(BaseModel):
    text: str
    language: str = "Hindi"


def get_language_reminder(language: str):
    """Inject a strong per-request reminder so the model doesn't drift."""
    if language == "Hinglish":
        return {
            "role": "system",
            "content": (
                "REMINDER: Reply ONLY in Hinglish (Roman script). "
                "Do NOT use Devanagari or Urdu script. "
                "Do NOT mention or comment on the user's language. Just answer directly."
            )
        }
    return {
        "role": "system",
        "content": (
            "याद रखें: केवल देवनागरी हिंदी में जवाब दें। उर्दू लिपि या अंग्रेज़ी न लिखें। "
            "उपयोगकर्ता की भाषा का कोई उल्लेख न करें — सीधे जवाब दें।"
        )
    }


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    global chat_history, current_language
    try:
        if not request.text:
            raise HTTPException(status_code=400, detail="Text is required")
        
        # If user switched language, CLEAR history and set new system prompt
        if request.language != current_language:
            current_language = request.language
            chat_history = [get_system_prompt(current_language)]
        
        chat_history.append({"role": "user", "content": request.text})
        
        # Build messages with a language enforcement reminder at the end
        enforcement = get_language_reminder(current_language)
        messages_to_send = chat_history + [enforcement]
        
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages_to_send,
            temperature=0.7,
            max_tokens=1024,
        )
        
        response_text = completion.choices[0].message.content
        chat_history.append({"role": "assistant", "content": response_text})
        
        return {"response": response_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/voice")
async def voice_endpoint(audio: UploadFile = File(...), language: str = Form("Hindi")):
    global chat_history, current_language
    try:
        temp_dir = Path("temp_audio")
        temp_dir.mkdir(exist_ok=True)
        file_path = temp_dir / audio.filename
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(audio.file, buffer)
            
        # Groq STT (Whisper)
        with open(file_path, "rb") as file:
            transcription = client.audio.transcriptions.create(
              file=(audio.filename, file.read()),
              model="whisper-large-v3",
              response_format="json",
            )
        
        user_text = transcription.text
        
        # Cleanup temp file
        os.remove(file_path)
        
        # If user switched language, CLEAR history and set new prompt
        if language != current_language:
            current_language = language
            chat_history = [get_system_prompt(current_language)]
        
        # Pass to LLM
        chat_history.append({"role": "user", "content": user_text})
        
        # Add language enforcement reminder
        enforcement = get_language_reminder(current_language)
        messages_to_send = chat_history + [enforcement]
        
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages_to_send,
            temperature=0.7,
            max_tokens=1024,
        )
        
        response_text = completion.choices[0].message.content
        chat_history.append({"role": "assistant", "content": response_text})
        
        return {
            "transcribed_text": user_text,
            "detected_language": language,
            "response": response_text
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/clear")
async def clear_endpoint():
    global chat_history, current_language
    chat_history = [get_system_prompt(current_language)]
    return {"status": "success"}


# Serve frontend
frontend_path = Path(__file__).parent / "frontend"
if frontend_path.exists():
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
