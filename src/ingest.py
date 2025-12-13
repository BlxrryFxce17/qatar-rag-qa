import os
import fitz  # pymupdf
from fastembed import TextEmbedding
import numpy as np
from tqdm import tqdm
from pdf2image import convert_from_path
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
DATA_PATH = os.path.join("data", "qatar_test_doc.pdf")
OUT_PATH = os.path.join("data", "qatar_chunks_embeddings.npz")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200


def load_pdf_text(path: str):
    doc = fitz.open(path)
    pages = []
    for page_idx in range(len(doc)):
        page = doc.load_page(page_idx)
        text = page.get_text("text")
        pages.append({"page_num": page_idx + 1, "text": text})
    return pages


def chunk_pages(pages):
    chunks = []

    # 1) normal text chunks
    for p in pages:
        text = p["text"]
        page_num = p["page_num"]
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append(
                    {
                        "id": f"page{page_num}_offset{start}",
                        "text": chunk_text,
                        "page_num": page_num,
                    }
                )
            start = end - CHUNK_OVERLAP

    # 2) OCR chunks (full-page text for now)
    ocr_chunks = ocr_pdf_pages(DATA_PATH)
    chunks.extend(ocr_chunks)

    return chunks

def ocr_pdf_pages(pdf_path: str, dpi: int = 300):
    """
    Run OCR on all pages of a PDF and return a list of dicts:
    [{"page_num": int, "text": str, "id": str}, ...]
    """
    images = convert_from_path(pdf_path, dpi=dpi)
    ocr_chunks = []

    for i, img in enumerate(images, start=1):
        text = pytesseract.image_to_string(img, lang="eng").strip()
        if not text:
            continue

        ocr_chunks.append(
            {
                "id": f"ocr_page{i}",
                "text": text,
                "page_num": i,
            }
        )
    return ocr_chunks


def main():
    pages = load_pdf_text(DATA_PATH)
    chunks = chunk_pages(pages)
    print("Total chunks:", len(chunks))

    embedder = TextEmbedding()

    texts = [c["text"] for c in chunks]
    page_nums = np.array([c["page_num"] for c in chunks], dtype=np.int32)

    embs = []
    for t in tqdm(texts, desc="Embedding chunks"):
        emb = list(embedder.embed([t]))[0]
        embs.append(emb)
    embs = np.asarray(embs, dtype="float32")

    np.savez_compressed(
        OUT_PATH,
        texts=np.array(texts, dtype=object),
        page_nums=page_nums,
        embs=embs,
    )
    print("Saved to:", OUT_PATH)
    print("Emb shape:", embs.shape)


if __name__ == "__main__":
    main()
