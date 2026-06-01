import torch
import warnings
from transformers import pipeline, AutoTokenizer, AutoModel, AutoModelForCausalLM
import sys
import os

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.prompts import get_system_prompt

# Suppress specific FP16 warnings
warnings.filterwarnings("ignore", message=".*FP16 is not supported on CPU.*")

class LazyModels:
    """
    Handles lazy loading of models to prevent OOM errors.
    Models are loaded into memory only when they are first requested.
    """
    def __init__(self):
        self._whisper_pipe = None
        
        self._bge_tokenizer = None
        self._bge_model = None
        
        self._qwen_tokenizer = None
        self._qwen_model = None

    def _load_whisper(self):
        if self._whisper_pipe is None:
            print(f"Loading Whisper model: {config.WHISPER_MODEL} on CPU...")
            self._whisper_pipe = pipeline(
                "automatic-speech-recognition",
                model=config.WHISPER_MODEL,
                device="cpu", # Force CPU to save GPU/MPS memory for Qwen
                torch_dtype=torch.float32
            )
            print("Whisper model loaded on CPU.")

    def _load_bge(self):
        if self._bge_model is None:
            print(f"Loading BGE-M3 model on CPU...")
            self._bge_tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)
            self._bge_model = AutoModel.from_pretrained(config.EMBEDDING_MODEL).to("cpu") # Force CPU
            self._bge_model.eval()
            print("BGE-M3 model loaded on CPU.")

    def _load_qwen(self):
        if self._qwen_model is None:
            print(f"Loading Qwen model: {config.LLM_MODEL} on CPU...")
            self._qwen_tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
            
            # Force CPU loading and stable dtype
            model_kwargs = {
                "device_map": "cpu",
                "torch_dtype": torch.float32,
            }
            
            self._qwen_model = AutoModelForCausalLM.from_pretrained(
                config.LLM_MODEL,
                **model_kwargs
            )
            print(f"Qwen model loaded successfully on CPU.")

    def transcribe(self, audio_path: str) -> str:
        """Transcribes audio to text."""
        if not audio_path:
            return ""
        self._load_whisper()
        try:
            result = self._whisper_pipe(audio_path, generate_kwargs={"task": "transcribe"})
            text = result.get("text", "").strip()
            return text
        except Exception as e:
            print(f"Error during transcription: {e}")
            return ""

    def embed_text(self, text: str) -> list:
        """Generates dense vector embeddings for a given text using BGE-M3."""
        if not text.strip():
            return [0.0] * config.EMBEDDING_DIM
        self._load_bge()
        
        encoded_input = self._bge_tokenizer(
            text, padding=True, truncation=True, return_tensors='pt', max_length=512
        ).to("cpu")

        with torch.no_grad():
            model_output = self._bge_model(**encoded_input)
            sentence_embeddings = model_output[0][:, 0]
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        
        return sentence_embeddings[0].cpu().numpy().tolist()
    
    def embed_batch(self, texts: list) -> list:
        """Generates embeddings for a batch of texts."""
        if not texts:
            return []
        self._load_bge()
            
        encoded_input = self._bge_tokenizer(
            texts, padding=True, truncation=True, return_tensors='pt', max_length=512
        ).to("cpu")
        
        with torch.no_grad():
            model_output = self._bge_model(**encoded_input)
            sentence_embeddings = model_output[0][:, 0]
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
            
        return sentence_embeddings.cpu().numpy().tolist()

    def generate_response(self, user_query: str, context_chunks: list) -> str:
        """Generates a Hindi response using Qwen."""
        self._load_qwen()
        
        context_str = "\n".join([f"- {chunk['text']}" for chunk in context_chunks])
        if not context_str:
            context_str = "No specific context found. Use your general knowledge but adhere strictly to the rules."

        system_prompt = get_system_prompt()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context Information:\n{context_str}\n\nQuestion:\n{user_query}"}
        ]

        text = self._qwen_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        model_inputs = self._qwen_tokenizer([text], return_tensors="pt").to(config.DEVICE)

        with torch.no_grad():
            generated_ids = self._qwen_model.generate(
                model_inputs.input_ids,
                max_new_tokens=512,
                temperature=0.3,
                repetition_penalty=1.1
            )
            
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self._qwen_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response.strip()

# Global singleton to share loaded models
models = LazyModels()
