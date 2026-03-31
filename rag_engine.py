"""
RAG Engine — Core retrieval-augmented generation pipeline.
Handles: text chunking, embedding, FAISS indexing, retrieval, and LLM query.
"""

import os
import json
import logging
import numpy as np
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── Globals ──────────────────────────────────────────────────────────
_model = None
_index = None
_chunks = []          # List of {"text": ..., "file": ..., "chunk_id": ...}
_dimension = 384      # all-MiniLM-L6-v2 output dimension


def _get_embedding_model():
    """Lazy-load the sentence-transformers model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model (all-MiniLM-L6-v2)…")
        _model = SentenceTransformer('all-MiniLM-L6-v2')
        logger.info("Embedding model loaded.")
    return _model


# ── Text Chunking ────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks by word count.
    """
    words = text.split()
    if not words:
        return []
    
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    
    return chunks


# ── Indexing ─────────────────────────────────────────────────────────
def add_document(text: str, filename: str, index_dir: str = "index_store"):
    """
    Chunk a document, embed it, and add to the FAISS index.
    """
    import faiss

    global _index, _chunks

    model = _get_embedding_model()
    new_chunks = chunk_text(text)
    
    if not new_chunks:
        logger.warning(f"No chunks produced from {filename}")
        return 0

    # Create embeddings
    embeddings = model.encode(new_chunks, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype='float32')

    # Initialise or extend FAISS index
    if _index is None:
        _index = faiss.IndexFlatL2(_dimension)
    
    _index.add(embeddings)

    # Store metadata
    base_id = len(_chunks)
    for i, c in enumerate(new_chunks):
        _chunks.append({
            "text": c,
            "file": filename,
            "chunk_id": base_id + i,
        })

    # Persist to disk
    _save_index(index_dir)

    logger.info(f"Indexed {len(new_chunks)} chunks from '{filename}'")
    return len(new_chunks)


def remove_document(filename: str, index_dir: str = "index_store"):
    """
    Remove all chunks belonging to a file and rebuild the index.
    """
    import faiss

    global _index, _chunks

    remaining = [c for c in _chunks if c["file"] != filename]
    
    if len(remaining) == len(_chunks):
        return  # nothing removed

    _chunks = []
    _index = None

    if remaining:
        model = _get_embedding_model()
        texts = [c["text"] for c in remaining]
        embeddings = model.encode(texts, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype='float32')

        _index = faiss.IndexFlatL2(_dimension)
        _index.add(embeddings)

        for i, c in enumerate(remaining):
            _chunks.append({
                "text": c["text"],
                "file": c["file"],
                "chunk_id": i,
            })
    
    _save_index(index_dir)
    logger.info(f"Removed document '{filename}' from index.")


# ── Retrieval ────────────────────────────────────────────────────────
def search(query: str, top_k: int = 5) -> list[dict]:
    """
    Retrieve the top-k most similar chunks for a query.
    """
    if _index is None or _index.ntotal == 0:
        return []

    model = _get_embedding_model()
    query_vec = model.encode([query], show_progress_bar=False)
    query_vec = np.array(query_vec, dtype='float32')

    distances, indices = _index.search(query_vec, min(top_k, _index.ntotal))

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(_chunks):
            continue
        chunk = _chunks[idx]
        results.append({
            "text": chunk["text"],
            "file": chunk["file"],
            "score": float(dist),
        })
    
    return results


# ── LLM Query ───────────────────────────────────────────────────────
def query(question: str, top_k: int = 5) -> dict:
    """
    Full RAG pipeline: retrieve context → build prompt → call LLM.
    Returns dict with 'answer' and 'sources'.
    """
    if _index is None or _index.ntotal == 0:
        return {
            "answer": "No documents have been uploaded yet. Please upload some study materials first, then ask me a question!",
            "sources": [],
        }

    # Retrieve relevant chunks
    results = search(question, top_k=top_k)
    
    if not results:
        return {
            "answer": "I couldn't find relevant information in your documents for that question. Try rephrasing or upload more materials.",
            "sources": [],
        }

    # Build context
    context_parts = []
    sources = []
    seen_files = set()
    for r in results:
        context_parts.append(r["text"])
        if r["file"] not in seen_files:
            sources.append(r["file"])
            seen_files.add(r["file"])

    context = "\n\n---\n\n".join(context_parts)

    # System prompt
    system_prompt = (
        "You are an intelligent educational assistant. You help students understand "
        "their study materials by answering questions based on the provided context. "
        "Be thorough, clear, and educational in your responses. "
        "If the context doesn't contain enough information, say so honestly. "
        "Always cite which document(s) your answer is based on."
    )

    user_prompt = (
        f"Based on the following context from uploaded study materials, "
        f"answer the student's question.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        f"Provide a clear, educational answer with references to the source documents."
    )

    # Call LLM
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    
    try:
        if provider == "openai":
            answer = _call_openai(system_prompt, user_prompt)
        else:
            answer = _call_ollama(system_prompt, user_prompt)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        answer = (
            f"I found relevant information in your documents but couldn't generate "
            f"a response due to an error: {str(e)}.\n\n"
            f"**Relevant excerpts:**\n\n"
            + "\n\n---\n\n".join(context_parts[:3])
        )

    return {
        "answer": answer,
        "sources": sources,
    }


def _call_openai(system_prompt: str, user_prompt: str) -> str:
    """Call OpenAI GPT API."""
    from openai import OpenAI
    
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=1024,
    )
    return response.choices[0].message.content


def _call_ollama(system_prompt: str, user_prompt: str) -> str:
    """Call local Ollama API."""
    import requests
    
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3")
    
    response = requests.post(
        f"{ollama_url}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.3,
            },
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    return data.get("message", {}).get("content", "No response from model.")


# ── Persistence ──────────────────────────────────────────────────────
def _save_index(index_dir: str):
    """Save FAISS index and chunk metadata to disk."""
    import faiss
    
    os.makedirs(index_dir, exist_ok=True)
    
    if _index is not None:
        faiss.write_index(_index, os.path.join(index_dir, "faiss.index"))
    
    with open(os.path.join(index_dir, "chunks.json"), 'w', encoding='utf-8') as f:
        json.dump(_chunks, f, ensure_ascii=False)


def load_index(index_dir: str = "index_store"):
    """Load FAISS index and chunk metadata from disk."""
    import faiss
    
    global _index, _chunks
    
    index_path = os.path.join(index_dir, "faiss.index")
    chunks_path = os.path.join(index_dir, "chunks.json")
    
    if os.path.exists(index_path) and os.path.exists(chunks_path):
        _index = faiss.read_index(index_path)
        with open(chunks_path, 'r', encoding='utf-8') as f:
            _chunks = json.load(f)
        logger.info(f"Loaded index with {_index.ntotal} vectors and {len(_chunks)} chunks.")
    else:
        logger.info("No existing index found. Starting fresh.")
        _index = None
        _chunks = []


def get_indexed_files() -> list[str]:
    """Return unique filenames currently in the index."""
    return list(set(c["file"] for c in _chunks))


def get_stats() -> dict:
    """Return index statistics."""
    return {
        "total_chunks": len(_chunks),
        "total_vectors": _index.ntotal if _index else 0,
        "indexed_files": get_indexed_files(),
        "num_files": len(set(c["file"] for c in _chunks)),
    }
