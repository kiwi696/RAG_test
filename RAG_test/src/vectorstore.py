import os
import pickle
from typing import List, Dict, Any
import numpy as np
import faiss

def build_faiss_index(embeddings: np.ndarray):
    """Create a FAISS index (cosine via normalized inner product).

    Returns the index object.
    """
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    # normalize embeddings to use inner product as cosine
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index

def save_index(index: faiss.Index, texts: List[str], metadatas: List[Dict[str, Any]], dirpath: str):
    os.makedirs(dirpath, exist_ok=True)
    faiss.write_index(index, os.path.join(dirpath, "index.faiss"))
    with open(os.path.join(dirpath, "store.pkl"), "wb") as f:
        pickle.dump({"texts": texts, "metadatas": metadatas}, f)

def load_index(dirpath: str):
    idx_path = os.path.join(dirpath, "index.faiss")
    store_path = os.path.join(dirpath, "store.pkl")
    if not os.path.exists(idx_path) or not os.path.exists(store_path):
        raise FileNotFoundError("Index or store not found in: " + dirpath)
    index = faiss.read_index(idx_path)
    with open(store_path, "rb") as f:
        data = pickle.load(f)
    texts = data.get("texts", [])
    metadatas = data.get("metadatas", [])
    return index, texts, metadatas

def search_index(index: faiss.Index, query_emb: np.ndarray, top_k: int = 5):
    # normalize query
    q = query_emb.copy()
    faiss.normalize_L2(q)
    D, I = index.search(q, top_k)
    return D, I
