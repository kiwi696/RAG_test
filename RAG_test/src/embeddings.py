import os
from typing import List
import numpy as np
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEFAULT_EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

def _use_openai_embeddings(texts: List[str], model: str = DEFAULT_EMBED_MODEL):
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("openai package not available: " + str(e))

    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set in environment")

    client = OpenAI(api_key=OPENAI_API_KEY)
    embeddings = []
    for i in range(0, len(texts), 64):
        batch = texts[i : i + 64]
        res = client.embeddings.create(model=model, input=batch)
        for item in res.data:
            # new API: item.embedding
            embeddings.append(item.embedding)
    return np.array(embeddings, dtype="float32")


def get_embeddings(texts: List[str], method: str = "openai"):
    """Return np.array of embeddings for a list of texts.

    method: 'openai' (requires OPENAI_API_KEY) or 'sbert' (uses sentence-transformers locally)
    """
    if method == "openai":
        return _use_openai_embeddings(texts)

    elif method == "sbert":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        return emb.astype("float32")

    else:
        raise ValueError("Unknown embedding method: " + method)
