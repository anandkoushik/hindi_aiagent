import gradio as gr
import logging
import torch
import warnings

# Suppress annoying warnings
warnings.filterwarnings("ignore")

try:
    from multilingual_voice_chatbot import VoiceChatbot
except ImportError as e:
    raise ImportError(f"पाइपलाइन लोड करने में विफल: {e}")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gui")

print("मॉडल इनिशियलाइज़ हो रहे हैं... कृपया प्रतीक्षा करें।")
pipeline = VoiceChatbot(
    whisper_model="tiny", 
    llm_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", 
    low_vram=True
)

def process_input(audio_path, text_input, history):
    if audio_path is not None:
        # Process audio input
        yield history + [((audio_path,), "⏳ सुन रहा हूँ...")]
        try:
            response = pipeline.process_audio(audio_path)
            bot_reply = response.llm_response
            user_msg = f"🎙️ {response.transcribed_text}"
            yield history + [(user_msg, bot_reply)]
        except Exception as e:
            logger.exception("ऑडियो प्रोसेस करने में त्रुटि")
            yield history + [("🎙️ [ऑडियो]", f"❌ त्रुटि: {e}")]
            
    elif text_input and text_input.strip():
        # Process text input
        yield history + [(text_input, "⏳ सोच रहा हूँ...")]
        try:
            bot_reply = pipeline.process_text(text_input)
            yield history + [(text_input, bot_reply)]
        except Exception as e:
            logger.exception("टेक्स्ट प्रोसेस करने में त्रुटि")
            yield history + [(text_input, f"❌ त्रुटि: {e}")]
    else:
        yield history

def clear_session():
    pipeline._session.clear()
    return []

# Custom CSS for ChatGPT-style UI
css = """
footer {display: none !important;}
body, .gradio-container {background-color: #343541 !important; color: #ececf1 !important; font-family: 'Inter', system-ui, sans-serif;}
.chatbot-container {border: none !important; background: transparent !important; box-shadow: none !important; margin-bottom: 20px;}
.message-wrap {border-radius: 0px !important; border: none !important;}
.user {background-color: #343541 !important; color: #ececf1 !important; border: none !important;}
.bot {background-color: #444654 !important; color: #d1d5db !important; border: none !important;}
.message {padding: 20px !important; margin: 0 !important; width: 100% !important;}
h1, h2 {text-align: center; color: #d1d5db !important; margin-top: 15px; font-weight: 500;}
.text-center {color: #9ca3af !important; text-align: center;}
.input-container {background-color: #40414f !important; border-radius: 12px !important; border: 1px solid #565869 !important; padding: 10px; margin: 0 auto; max-width: 800px; box-shadow: 0 0 15px rgba(0,0,0,0.1);}
input, textarea {background-color: transparent !important; color: #ececf1 !important; border: none !important; box-shadow: none !important;}
input:focus, textarea:focus {outline: none !important; box-shadow: none !important;}
button.primary {background-color: #10a37f !important; border: none !important; color: white !important; border-radius: 6px !important;}
button.primary:hover {background-color: #1a7f64 !important;}
button.secondary {background-color: transparent !important; border: 1px solid #565869 !important; color: #d1d5db !important;}
"""

with gr.Blocks(title="हिंदी एआई", theme=gr.themes.Base(neutral_hue="slate", primary_hue="emerald"), css=css) as demo:
    with gr.Row():
        with gr.Column(scale=1):
            pass
        with gr.Column(scale=2, elem_classes="text-center"):
            import os
            if os.path.exists("logo.png"):
                gr.Image("logo.png", show_label=False, show_download_button=False, container=False, height=50)
            gr.Markdown("## हिंदी एआई", elem_classes="text-center")
        with gr.Column(scale=1):
            pass
    
    with gr.Column(elem_classes="chatbot-container"):
        chatbot = gr.Chatbot(
            label="बातचीत", 
            height=600, 
            show_label=False,
            bubble_full_width=True,
            avatar_images=("https://api.dicebear.com/7.x/initials/svg?seed=U", "https://api.dicebear.com/7.x/initials/svg?seed=AI&backgroundColor=10a37f")
        )
        
    with gr.Column(elem_classes="input-container"):
        with gr.Row():
            with gr.Column(scale=8):
                text_input = gr.Textbox(
                    placeholder="Message हिंदी एआई...", 
                    show_label=False,
                    container=False,
                    lines=1,
                    max_lines=5
                )
            with gr.Column(scale=1, min_width=50):
                audio_input = gr.Audio(
                    source="microphone", 
                    type="filepath", 
                    label="Audio",
                    show_label=False
                )
        with gr.Row():
            submit_btn = gr.Button("Send", variant="primary")
            clear_btn = gr.Button("Clear Chat", variant="secondary")
        
    submit_btn.click(
        fn=process_input,
        inputs=[audio_input, text_input, chatbot],
        outputs=[chatbot]
    ).then(
        lambda: (None, ""), 
        inputs=None,
        outputs=[audio_input, text_input]
    )
    
    text_input.submit(
        fn=process_input,
        inputs=[audio_input, text_input, chatbot],
        outputs=[chatbot]
    ).then(
        lambda: (None, ""), 
        inputs=None,
        outputs=[audio_input, text_input]
    )
    
    clear_btn.click(
        fn=clear_session, 
        inputs=None, 
        outputs=[chatbot]
    )

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=True, quiet=True)
