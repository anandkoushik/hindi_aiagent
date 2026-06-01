#!/usr/bin/env python3
import sys
import time

try:
    from multilingual_hindi_chatbot import ChatBot, LanguageDetector
except ImportError as e:
    print(f"Failed to import modules: {e}")
    sys.exit(1)

def main():
    print("Initializing components...")
    detector = LanguageDetector()
    
    # Using 'none' quantization for CPU or standard GPU, but you can change to 8bit/4bit
    bot = ChatBot(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        quantize="none",
        low_vram=True  # Ensure it runs smoothly even on limited hardware
    )
    
    test_inputs = [
        "What is machine learning?",          # English
        "मशीन लर्निंग क्या है?",               # Hindi
        "machine learning kya hota hai?",     # Hinglish
        "tum kaise ho?",                      # Hinglish casual
        "Explain quantum computing simply."   # English complex
    ]

    print("\n--- Starting Tests ---")
    for text in test_inputs:
        print(f"\n[{detector.detect(text).name}] Input: {text}")
        print("Assistant: ", end="", flush=True)
        start_time = time.time()
        
        try:
            bot.generate(text, stream=True)
        except Exception as e:
            print(f"\nError generating response: {e}")
            
        print(f"   [Time: {time.time() - start_time:.2f}s]")

if __name__ == "__main__":
    main()
