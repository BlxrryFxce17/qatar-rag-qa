import os
import numpy as np
from fastembed import TextEmbedding
from typing import List, Dict

NPZ_PATH = os.path.join("data", "qatar_chunks_embeddings.npz")
embedder = TextEmbedding()

data = np.load(NPZ_PATH, allow_pickle=True)
TEXTS = data["texts"]
PAGE_NUMS = data["page_nums"]
EMBS = data["embs"]  # shape: (N, D)


def retrieve(query: str, k: int = 5) -> List[Dict]:
    q_emb = list(embedder.embed([query]))[0]
    q_emb = np.asarray(q_emb, dtype="float32")

    # cosine similarity
    norms = np.linalg.norm(EMBS, axis=1) * np.linalg.norm(q_emb)
    sims = (EMBS @ q_emb) / (norms + 1e-9)

    idx = np.argsort(-sims)[:k]

    results = []
    for i in idx:
        results.append(
            {
                "text": str(TEXTS[i]),
                "page_num": int(PAGE_NUMS[i]),
                "score": float(sims[i]),
            }
        )
    return results


if __name__ == "__main__":
    q = "What is Qatar's projected real GDP growth in 2025?"
    hits = retrieve(q, k=3)
    print("Number of hits:", len(hits))
    for h in hits:
        print(f"[page {h['page_num']}] score={h['score']:.4f}")
        print(h["text"][:400])
        print("-" * 80)
