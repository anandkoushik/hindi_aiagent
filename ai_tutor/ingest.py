import os
import sys
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
import config
from core.models import models
from core.rag import FaissManager

def ingest_all():
    faiss_mgr = FaissManager()
    faiss_mgr.create_new_index()

    if not os.path.exists(config.DOCUMENTS_DIR):
        print(f"Directory {config.DOCUMENTS_DIR} not found.")
        return

    files = list(Path(config.DOCUMENTS_DIR).glob("*.txt"))
    if not files:
        print("No documents found to ingest.")
        return

    all_chunks = []
    
    # Use LangChain's RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE * 5, # Characters instead of words
        chunk_overlap=config.CHUNK_OVERLAP * 5,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    for file_path in files:
        print(f"Processing {file_path.name}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
            chunks = text_splitter.split_text(text)
            all_chunks.extend(chunks)

    if not all_chunks:
        print("No text extracted.")
        return

    print(f"Total chunks to embed: {len(all_chunks)}")
    
    all_embeddings = []
    batch_size = 16
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i+batch_size]
        print(f"Embedding batch {i//batch_size + 1}/{(len(all_chunks)-1)//batch_size + 1}...")
        embeddings = models.embed_batch(batch)
        all_embeddings.extend(embeddings)

    faiss_mgr.add_documents(all_embeddings, all_chunks)
    faiss_mgr.save_index()
    print("Ingestion complete!")

if __name__ == "__main__":
    ingest_all()
