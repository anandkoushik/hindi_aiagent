import os
import json
import logging
from typing import List, Dict, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class HindiKnowledgeBase:
    """
    RAG system using FAISS and BAAI/bge-m3 embedding model for semantic search.
    Handles Hindi, Hinglish, and English text retrieval.
    """
    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cpu"):
        """Initialize the embedding model and FAISS index."""
        logger.info(f"Loading embedding model: {model_name} on {device}")
        
        # Determine optimal device (use MPS on Apple Silicon if available)
        import torch
        if device == "cpu" and torch.backends.mps.is_available():
            device = "mps"
        elif device == "cpu" and torch.cuda.is_available():
            device = "cuda"
            
        self.encoder = SentenceTransformer(model_name, device=device)
        
        # BGE-M3 output dimension is 1024
        self.dimension = self.encoder.get_sentence_embedding_dimension()
        
        # Using IndexFlatIP for Cosine Similarity (assuming embeddings are normalized)
        self.index = faiss.IndexFlatIP(self.dimension)
        
        self.documents: List[Dict[str, Any]] = []
        logger.info(f"RAG Initialized with dimension: {self.dimension}")

    def ingest_dataset(self, json_path: str) -> None:
        """Load dataset from JSON and add to FAISS index."""
        if not os.path.exists(json_path):
            logger.warning(f"Dataset {json_path} not found. Skipping RAG ingestion.")
            return

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.documents = data
        texts_to_embed = []

        # We will embed a combination of Hinglish and English to improve retrieval 
        # when users search in those formats, but return the Hindi text as the fact.
        for item in data:
            # Combine the keys into a single rich text block for embedding
            combined_text = f"{item.get('topic', '')}: {item.get('hinglish', '')} | {item.get('hindi', '')} | {item.get('english', '')}"
            texts_to_embed.append(combined_text)

        if not texts_to_embed:
            logger.warning("No texts found to embed.")
            return

        logger.info(f"Embedding {len(texts_to_embed)} documents with BGE-M3...")
        # Encode and normalize for Inner Product to act as Cosine Similarity
        embeddings = self.encoder.encode(texts_to_embed, normalize_embeddings=True, show_progress_bar=False)
        
        # Convert to float32 numpy array as required by FAISS
        embeddings_np = np.array(embeddings).astype("float32")
        
        self.index.add(embeddings_np)
        logger.info(f"Successfully added {self.index.ntotal} documents to FAISS index.")

    def retrieve(self, query: str, top_k: int = 2) -> str:
        """Search the FAISS index for the most relevant documents."""
        if self.index.ntotal == 0:
            return ""

        # Encode query and normalize
        query_embedding = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)
        query_np = np.array(query_embedding).astype("float32")

        # Perform search
        distances, indices = self.index.search(query_np, top_k)
        
        retrieved_contexts = []
        # distance thresholds can be added here if needed
        for idx in indices[0]:
            if idx != -1 and idx < len(self.documents):
                doc = self.documents[idx]
                retrieved_contexts.append(f"Fact [{doc.get('topic')}]: {doc.get('hindi')}")

        if not retrieved_contexts:
            return ""

        return "\n".join(retrieved_contexts)
