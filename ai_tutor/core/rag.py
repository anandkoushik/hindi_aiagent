import faiss
import numpy as np
import pickle
import sys
import os

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.models import models
from core.prompts import REJECTED_TOPICS

class FaissManager:
    def __init__(self):
        self.index = None
        self.chunks = []
        self.load_index()

    def create_new_index(self):
        """Creates a fresh Inner Product FAISS index (Cosine Similarity for normalized vectors)."""
        self.index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
        self.chunks = []
        print(f"Created new FAISS index (FlatIP) with dimension {config.EMBEDDING_DIM}")

    def add_documents(self, embeddings: list, text_chunks: list):
        if not embeddings or not text_chunks:
            return
        if self.index is None:
            self.create_new_index()
            
        embeddings_np = np.array(embeddings).astype('float32')
        self.index.add(embeddings_np)
        self.chunks.extend(text_chunks)
        print(f"Added {len(text_chunks)} chunks to FAISS. Total size: {self.index.ntotal}")

    def search(self, query_embedding: list, top_k: int = 3) -> list:
        if self.index is None or self.index.ntotal == 0:
            return []
            
        query_np = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_np, top_k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.chunks):
                results.append({
                    "text": self.chunks[idx],
                    "score": distances[0][i]
                })
        return results

    def save_index(self):
        if self.index is None:
            return
        os.makedirs(os.path.dirname(config.FAISS_INDEX_PATH), exist_ok=True)
        faiss.write_index(self.index, str(config.FAISS_INDEX_PATH))
        with open(config.CHUNKS_PATH, 'wb') as f:
            pickle.dump(self.chunks, f)
        print("FAISS index saved successfully.")

    def load_index(self):
        if os.path.exists(config.FAISS_INDEX_PATH) and os.path.exists(config.CHUNKS_PATH):
            try:
                self.index = faiss.read_index(str(config.FAISS_INDEX_PATH))
                with open(config.CHUNKS_PATH, 'rb') as f:
                    self.chunks = pickle.load(f)
                print(f"Loaded FAISS index containing {self.index.ntotal} chunks.")
            except Exception as e:
                print(f"Failed to load FAISS index: {e}")
                self.create_new_index()
        else:
            self.create_new_index()

class RetrievalPipeline:
    def __init__(self):
        self.faiss_mgr = FaissManager()

    def process_query(self, user_query: str) -> str:
        if not user_query.strip():
            return "कृपया अपना प्रश्न पूछें।" # Hindi fallback
            
        lower_query = user_query.lower()
        for rejected in REJECTED_TOPICS:
            if rejected.lower() in lower_query:
                # Fast rejection possible here, but letting LLM handle it for natural language
                pass

        # Use global lazy models
        query_embedding = models.embed_text(user_query)
        context_chunks = self.faiss_mgr.search(query_embedding, top_k=3)
        response = models.generate_response(user_query, context_chunks)
        
        return response
