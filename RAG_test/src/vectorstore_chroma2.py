import os
import pickle
from typing import List, Dict, Any, Tuple
import numpy as np
from embeddings import get_embeddings

# chromadb is optional; attempt import at runtime and fall back to local store.pkl behavior
try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except Exception:
    chromadb = None
    Settings = None
    CHROMADB_AVAILABLE = False


def create_or_load_collection(dirpath: str, name: str = "pdf_collection"):
    os.makedirs(dirpath, exist_ok=True)
    if not CHROMADB_AVAILABLE:
        return None, None
    try:
        client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=dirpath))
        try:
            collection = client.get_collection(name)
        except Exception:
            collection = client.create_collection(name)
        return client, collection
    except Exception:
        client = chromadb.Client()
        try:
            collection = client.get_collection(name)
        except Exception:
            collection = client.create_collection(name)
        return client, collection


def save_chroma_index(texts: List[str], metadatas: List[Dict[str, Any]], embeddings, dirpath: str, name: str = "pdf_collection"):
    client, collection = create_or_load_collection(dirpath, name)
    # If chromadb is available, try to upsert; otherwise skip and rely on local store.pkl
    if CHROMADB_AVAILABLE and client is not None and collection is not None:
        ids = [str(i) for i in range(len(texts))]
        collection.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings)
        if hasattr(client, "persist") and callable(getattr(client, "persist")):
            try:
                client.persist()
            except Exception:
                pass
    # save a local store for fallback (always do this so ingest works without chromadb)
    os.makedirs(dirpath, exist_ok=True)
    with open(os.path.join(dirpath, "store.pkl"), "wb") as f:
        pickle.dump({"texts": texts, "metadatas": metadatas}, f)


def load_chroma_index(dirpath: str, name: str = "pdf_collection") -> Tuple[Any, Any, List[str], List[Dict[str, Any]]]:
    client, collection = create_or_load_collection(dirpath, name)
    texts = []
    metadatas = []
    if CHROMADB_AVAILABLE and client is not None and collection is not None:
        try:
            results = collection.get(include=["documents", "metadatas"]) 
            texts = results.get("documents", [])
            metadatas = results.get("metadatas", [])
        except Exception:
            texts = []
            metadatas = []

    # If no documents from chroma or chroma not available, load local store.pkl
    if not texts or (isinstance(texts, list) and len(texts) == 1 and len(texts[0]) == 0):
        store_path = os.path.join(dirpath, "store.pkl")
        if os.path.exists(store_path):
            with open(store_path, "rb") as f:
                data = pickle.load(f)
            texts = data.get("texts", [])
            metadatas = data.get("metadatas", [])
    return client, collection, texts, metadatas


def search_chroma(collection, query_embedding, top_k: int = 5, index_dir: str = None):
    # If chroma collection is available, try it first
    if CHROMADB_AVAILABLE and collection is not None:
        try:
            res = collection.query(query_embeddings=[query_embedding.tolist() if hasattr(query_embedding, "tolist") else query_embedding], n_results=top_k, include=["documents", "metadatas", "distances"])
            docs = res.get("documents", [[]])[0]
            if docs:
                return res
        except Exception:
            pass

    # fallback: load local store (try index_dir first)
    store_path = None
    if index_dir:
        p = os.path.join(index_dir, "store.pkl")
        if os.path.exists(p):
            store_path = p
    if not store_path:
        for cand in ["data/index1/store.pkl", "data/store.pkl", os.path.join(os.getcwd(), "data", "index1", "store.pkl")]:
            if os.path.exists(cand):
                store_path = cand
                break
    if store_path:
        with open(store_path, "rb") as f:
            data = pickle.load(f)
        texts = data.get("texts", [])
        if not texts:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        embs = get_embeddings(texts, method="sbert")
        q = np.array(query_embedding, dtype="float32")
        def norm(a):
            return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-10)
        embs_n = norm(embs)
        q_n = norm(q.reshape(1, -1))[0]
        sims = (embs_n @ q_n).reshape(-1)
        idx = sims.argsort()[::-1][:top_k]
        docs = [texts[i] for i in idx]
        metadatas = [data.get("metadatas", [])[i] if data.get("metadatas") else {} for i in idx]
        return {"ids": [list(map(str, idx))], "documents": [docs], "metadatas": [metadatas], "distances": [sims[idx].tolist()]}
    return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
