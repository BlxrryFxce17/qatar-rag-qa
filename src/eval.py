BENCH = [
    {
        "question": "What is Qatar's projected real GDP growth in 2025?",
        "expected_pages": {39},  # Table 1: Selected Macroeconomic Indicators
    },
    {
        "question": "What is the projected real GDP growth in 2024?",
        "expected_pages": {39},
    },
    {
        "question": "What is the projected hydrocarbon real GDP growth in 2026?",
        "expected_pages": {39},
    },
    {
        "question": "What is the current account surplus in 2023 as a percent of GDP?",
        "expected_pages": {36},  # Balance of Payments table
    },
    {
        "question": "What is Qatar's headline inflation in 2024?",
        "expected_pages": {39},
    },
    # add more covering text, tables, maybe figure captions
]



import numpy as np
from fastembed import TextEmbedding

EMB_PATH = "data/qatar_chunks_embeddings.npz"
TOP_K = 10


def load_index():
    data = np.load(EMB_PATH, allow_pickle=True)
    texts = data["texts"]
    page_nums = data["page_nums"]
    embs = data["embs"]
    return texts, page_nums, embs


def build_embedder():
    # Build once and reuse for all queries
    return TextEmbedding()


def search(query, embs, page_nums, embedder, top_k=TOP_K):
    # 1) embed query
    q_emb = np.asarray(list(embedder.embed([query]))[0], dtype="float32")

    # 2) cosine similarity with all chunk embeddings
    denom = (np.linalg.norm(embs, axis=1) * np.linalg.norm(q_emb) + 1e-8)
    sims = (embs @ q_emb) / denom

    # 3) top-k indices
    idx = np.argsort(-sims)[:top_k]
    return page_nums[idx], sims[idx]


def run_eval():
    texts, page_nums, embs = load_index()
    embedder = build_embedder()

    total = len(BENCH)
    hits = 0

    print(f"Running evaluation on {total} questions, top_k={TOP_K}\n")

    for item in BENCH:
        q = item["question"]
        expected = item["expected_pages"]

        retrieved_pages, scores = search(q, embs, page_nums, embedder, top_k=TOP_K)
        retrieved_pages_list = [int(p) for p in retrieved_pages]

        hit = any(p in expected for p in retrieved_pages_list)
        if hit:
            hits += 1

        print(f"Q: {q}")
        print(f"   Expected pages: {sorted(expected)}")
        print(f"   Retrieved pages (top-{TOP_K}): {retrieved_pages_list}")
        print(f"   Hit: {hit}\n")

    recall_at_k = hits / total if total > 0 else 0.0
    print(f"Recall@{TOP_K}: {hits}/{total} = {recall_at_k:.2f}")


if __name__ == "__main__":
    run_eval()
