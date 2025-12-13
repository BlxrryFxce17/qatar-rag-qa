import os
from typing import List, Dict
from dotenv import load_dotenv
import google.generativeai as genai

from retriever import retrieve

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)

MODEL_NAME = "models/gemini-2.5-flash"


def build_context(chunks: List[Dict]) -> str:
    parts = []
    for i, ch in enumerate(chunks, start=1):
        parts.append(
            f"[CHUNK {i} | page {ch.get('page_num')}] {ch['text']}"
        )
    return "\n\n".join(parts)


def answer_question(question: str, k: int = 5) -> str:
    retrieved = retrieve(question, k=k)

    if not retrieved:
        return "I could not find relevant information in the document for this question."

    context = build_context(retrieved)

    prompt = f"""
You are a QA assistant grounded in a single IMF Article IV report on Qatar.
Use ONLY the context below to answer the question.
Always mention the page numbers in parentheses when you use information from a chunk, like (page 35).

Document context:
{context}

Question: {question}

Answer in 4–6 sentences, using information only from the context above and including page references.
If the answer is not present, clearly say so.
"""

    model = genai.GenerativeModel(MODEL_NAME)
    resp = model.generate_content(prompt)
    return resp.text.strip()


if __name__ == "__main__":
    q = "What is Qatar's projected real GDP growth in 2025?"
    print(answer_question(q, k=5))
