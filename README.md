<div align="center">
  <h1>Qatar RAG Q&A</h1>
  <p>A document question-answering demo grounded in the IMF’s Qatar Article IV report. It finds relevant PDF passages and asks Gemini to answer with page references.</p>
  <p>
    <a href="report.pdf"><img src="https://img.shields.io/badge/Project_Report_(PDF)-24292F?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Project Report (PDF)" /></a>
    <a href="#getting-started"><img src="https://img.shields.io/badge/Run_Locally-2563EB?style=for-the-badge" alt="Run Locally" /></a>
    <a href="#evaluate-retrieval"><img src="https://img.shields.io/badge/Evaluate_Retrieval-2D8659?style=for-the-badge" alt="Evaluate Retrieval" /></a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&amp;logo=streamlit&amp;logoColor=white" alt="Streamlit" />
    <img src="https://img.shields.io/badge/FastEmbed-5964B7?style=for-the-badge" alt="FastEmbed" />
    <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&amp;logo=numpy&amp;logoColor=white" alt="NumPy" />
    <img src="https://img.shields.io/badge/Gemini-4285F4?style=for-the-badge&amp;logo=googlegemini&amp;logoColor=white" alt="Gemini" />
  </p>
</div>

---

## Features

- Extracts PDF text with PyMuPDF and can pick up scanned text with Poppler and Tesseract OCR.
- Embeds chunks with FastEmbed and ranks them by cosine similarity in NumPy.
- Passes the selected chunks and their page numbers to Gemini. The prompt asks for a source-grounded answer or an explicit “not found.”
- Offers a Streamlit interface and a small benchmark that checks whether retrieval finds expected pages.

## Getting Started

Use Python in a virtual environment. A Gemini API key is needed for generated answers, but not for the retrieval benchmark.

```sh
git clone https://github.com/BlxrryFxce17/qatar-rag-qa.git
cd qatar-rag-qa
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set **`GEMINI_API_KEY`** in your shell before starting the app. Use your own key and never commit it to this repository.

```sh
python -m streamlit run src/app_streamlit.py
```

Open the local address shown by Streamlit and ask a question about the report. The app uses the checked-in index at `data/qatar_chunks_embeddings.npz`. FastEmbed may download its embedding model on the first run.

## Rebuild the Index

The checked-in index is enough to start. To rebuild it, install Poppler and Tesseract OCR and make Poppler available on your `PATH`. The ingestion script sets Tesseract to a Windows path; adjust that path locally if your installation differs. From the repository root:

```sh
python -m src.ingest
```

This reads `data/qatar_test_doc.pdf` and writes its text chunks, page numbers, and embeddings to the NPZ index. Load only trusted index files: NumPy pickle loading is enabled for the text array.

## Evaluate Retrieval

```sh
python -m src.eval
```

The benchmark measures **Recall@10** over five hand-picked questions. A hit means at least one expected page appeared in the top 10 chunks. This checks retrieval, not the factual accuracy of Gemini's generated answers.

## How It Works

| Stage | Implementation |
| --- | --- |
| Extract and index | [src/ingest.py](src/ingest.py) |
| Rank chunks and return page numbers | [src/retriever.py](src/retriever.py) |
| Build document context and call Gemini | [src/qa_chain.py](src/qa_chain.py) |
| Show the answer | [src/app_streamlit.py](src/app_streamlit.py) |
| Evaluate page retrieval | [src/eval.py](src/eval.py) |

The current execution path uses a NumPy NPZ index. The repository also contains a Chroma artifact; this path does not require a Chroma service.

## Limitations and Next Steps

This is a research demo for one document. OCR can miss details and generated citations should be checked against the PDF. Possible next steps include multi-document indexing, metadata filters, a larger benchmark, and separate evaluation for answer accuracy and grounding.

## Author

Akash Verma ([BlxrryFxce17](https://github.com/BlxrryFxce17)). For background and implementation notes, see the [project report](report.pdf). Feedback is welcome through GitHub issues or pull requests.
