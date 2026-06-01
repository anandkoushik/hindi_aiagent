import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

# Ensure directories exist
os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

# Model Configurations
WHISPER_MODEL = "openai/whisper-small"
EMBEDDING_MODEL = "BAAI/bge-m3"
LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# FAISS Configuration
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "faiss_index.bin"
CHUNKS_PATH = VECTOR_STORE_DIR / "chunks.pkl"
EMBEDDING_DIM = 1024  # BGE-M3 outputs 1024-dimensional vectors
CHUNK_SIZE = 500      # Words per chunk
CHUNK_OVERLAP = 100   # Words overlap between chunks

# Device Configuration
# Determine best device: MPS for Apple Silicon, CUDA for NVIDIA, otherwise CPU
import torch
DEVICE = "cpu"  # Force CPU for compatibility

# Quantization
# Disable 4-bit quantization for stability on CPU
USE_4BIT = False
