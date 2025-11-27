import argparse
import os
from typing import List
import numpy as np

from pdf_loader import load_pdf_text, chunk_text
from embeddings import get_embeddings
from vectorstore import build_faiss_index, save_index, load_index, search_index
try:
    from vectorstore_chroma2 import save_chroma_index, load_chroma_index, search_chroma
except Exception:
    # chroma optional; if import fails, functions won't be used
    save_chroma_index = None
    load_chroma_index = None
    search_chroma = None

def ingest_pdf(pdf_path: str, index_dir: str, embed_method: str = "openai", vectorstore: str = "chroma"):
    pages = load_pdf_text(pdf_path)
    texts = []
    metadatas = []
    for i, p in enumerate(pages):
        chunks = chunk_text(p, chunk_size=1000, overlap=200)
        for j, c in enumerate(chunks):
            texts.append(c)
            metadatas.append({"page": i + 1, "chunk": j})

    print(f"總共產生 {len(texts)} 個 chunk，開始產生 embeddings...")
    embs = get_embeddings(texts, method=embed_method)
    if vectorstore == "chroma":
        if save_chroma_index is None:
            raise RuntimeError("chromadb support not available (missing package)")
        print("建立 Chroma 集合並儲存...")
        save_chroma_index(texts, metadatas, embs, index_dir)
        print(f"Chroma 索引已儲存在 {index_dir}")
    else:
        print("建立 FAISS index...")
        index = build_faiss_index(embs)
        save_index(index, texts, metadatas, index_dir)
        print(f"FAISS 索引已儲存在 {index_dir}")

def query_index(index_dir: str, q: str, k: int = 5, embed_method: str = "openai", vectorstore: str = "chroma"):
    # embed query
    q_emb = get_embeddings([q], method=embed_method)
    docs = []
    if vectorstore == "chroma":
        if load_chroma_index is None:
            raise RuntimeError("chromadb support not available (missing package)")
        client, collection, texts, metadatas = load_chroma_index(index_dir)
        res = search_chroma(collection, q_emb[0], top_k=k, index_dir=index_dir)
        docs = res.get("documents", [[]])[0]
    else:
        index, texts, metadatas = load_index(index_dir)
        D, I = search_index(index, q_emb, top_k=k)
        for idx in I[0]:
            if idx < 0 or idx >= len(texts):
                continue
            docs.append(texts[idx])
    # 使用本地擷取式摘要（已移除 LLM 呼叫）
    print(f"Retrieved {len(docs)} documents. 使用本地擷取式摘要（未呼叫 LLM）:")
    merged = "\n".join(docs)
    import re
    parts = re.split(r"[。？！\n]+", merged)
    candidates = []
    keywords = ["結論", "結果", "建議", "未來", "總結", "提升", "改進"]
    for p in parts:
        t = p.strip()
        if not t:
            continue
        score = 0
        for kf in keywords:
            if kf in t:
                score += 2
        score += min(len(t) / 40, 2)
        candidates.append((score, t))

    candidates.sort(key=lambda x: x[0], reverse=True)
    seen = set()
    out_sents = []
    for _, s in candidates:
        if s in seen:
            continue
        seen.add(s)
        out_sents.append(s + "。")
        if len(out_sents) >= 10:
            break

    print("--- 摘要（擷取式）---")
    for i, s in enumerate(out_sents, 1):
        print(f"{i}. {s}")

def main():
    parser = argparse.ArgumentParser(description="Simple RAG for PDF")
    sub = parser.add_subparsers(dest="cmd")

    p_ingest = sub.add_parser("ingest")
    p_ingest.add_argument("--pdf", required=True)
    p_ingest.add_argument("--index-dir", required=True)
    p_ingest.add_argument("--embed-method", default="openai", choices=["openai", "sbert"])
    p_ingest.add_argument("--vectorstore", default="chroma", choices=["chroma", "faiss"]) 

    p_query = sub.add_parser("query")
    p_query.add_argument("--index-dir", required=True)
    p_query.add_argument("--q", required=True)
    p_query.add_argument("--k", type=int, default=5)
    p_query.add_argument("--embed-method", default="openai", choices=["openai", "sbert"])
    p_query.add_argument("--vectorstore", default="chroma", choices=["chroma", "faiss"]) 

    args = parser.parse_args()
    if args.cmd == "ingest":
        ingest_pdf(args.pdf, args.index_dir, args.embed_method, args.vectorstore)
    elif args.cmd == "query":
        query_index(args.index_dir, args.q, args.k, args.embed_method, args.vectorstore)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
