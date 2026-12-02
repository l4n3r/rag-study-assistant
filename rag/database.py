"""Persistent, reusable indexes; nomic is unloaded after embedding requests."""
import hashlib
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from rag.config import CHROMA_DIR, EMBEDDING_MODEL, OLLAMA_URL


def create_vector_db(chunks, directory=CHROMA_DIR, embeddings=None):
    if not chunks:
        raise ValueError("No chunks to index.")
    by_id = {doc.metadata["chunk_id"]: doc for doc in chunks}
    fingerprint = hashlib.sha256((EMBEDDING_MODEL + "".join(sorted(by_id))).encode()).hexdigest()[:32]
    embeddings = embeddings or OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_URL,
                                                keep_alive=0, num_thread=2,
                                                client_kwargs={"timeout": 90})
    store = Chroma(collection_name="simple_" + fingerprint, persist_directory=str(directory),
                   embedding_function=embeddings)
    existing = set(store.get(include=[])["ids"])
    missing = sorted(set(by_id) - existing)
    for start in range(0, len(missing), 32):
        ids = missing[start:start + 32]
        store.add_documents([by_id[key] for key in ids], ids=ids)
    return store
