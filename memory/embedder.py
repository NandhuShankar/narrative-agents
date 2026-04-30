import hashlib
import chromadb
from sentence_transformers import SentenceTransformer

# Load model once at module level — downloads on first run (~80MB), cached after
_model = None
def get_model():
    global _model
    if _model is None:
        print("  Loading embedding model (first run only)...")
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model

# Persistent client — survives server restarts, stores to ./chroma_db/
_chroma = chromadb.PersistentClient(path="./chroma_db")

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping word-level chunks."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def embed_corpus(story_corpus: str) -> str:
    corpus_id = "c_" + hashlib.md5(story_corpus.encode()).hexdigest()[:16]

    # Check if already embedded
    existing = [c.name for c in _chroma.list_collections()]
    if corpus_id in existing:
        col = _chroma.get_collection(corpus_id)
        if col.count() > 0:
            print(f"  Corpus already embedded ({col.count()} chunks). Reusing.")
            return corpus_id

    chunks = chunk_text(story_corpus)
    print(f"  Embedding {len(chunks)} chunk(s)...")

    model = get_model()
    embeddings = model.encode(chunks, show_progress_bar=False).tolist()

    col = _chroma.get_or_create_collection(corpus_id)
    col.add(
        ids=[f"{corpus_id}_{i}" for i in range(len(chunks))],
        embeddings=embeddings,
        documents=chunks,
        metadatas=[{"chunk_index": i} for i in range(len(chunks))]
    )

    print(f"  Stored {len(chunks)} chunks in ChromaDB.")
    return corpus_id

def get_collection(corpus_id: str):
    return _chroma.get_collection(corpus_id)