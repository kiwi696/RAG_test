import sys
import os
# ensure project root is on sys.path so `src` package imports work
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.vectorstore_chroma2 import load_chroma_index, search_chroma
from src.embeddings import get_embeddings

def main():
    index_dir = "data/index1"
    q = "請整理這份 PDF 的主要結論"
    client, collection, texts, metadatas = load_chroma_index(index_dir)
    q_emb = get_embeddings([q], method="sbert")[0]
    res = search_chroma(collection, q_emb, top_k=5)
    print('Raw search result:', res)
    docs = res.get("documents", [[]])[0]
    print(f"Retrieved {len(docs)} documents.")
    # To avoid blocking on OpenAI (quota/network issues), produce an extractive summary locally.
    print("使用本地擷取式摘要（未呼叫 LLM），列出文件中的重點句：")
    merged = "\n".join(docs)
    # split by common Chinese sentence delimiters and newlines
    import re

    parts = re.split(r"[。？！\n]+", merged)
    candidates = []
    keywords = ["結論", "結果", "建議", "未來", "結論是", "總結", "可行", "可行性", "可改善", "提升", "改進"]
    for p in parts:
        t = p.strip()
        if not t:
            continue
        score = 0
        for k in keywords:
            if k in t:
                score += 2
        score += min(len(t) / 40, 2)  # longer sentences get slight boost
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

if __name__ == "__main__":
    main()
