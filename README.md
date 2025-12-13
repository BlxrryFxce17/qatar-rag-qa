# Qatar RAG QA

Interactive question-answering app over a Qatar PDF using a local Chroma vector store and an LLM backend.

## Folder layout

RAG/  
├── chroma_db/ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Chroma database (auto-created)  
├── data/  
│&nbsp;&nbsp;&nbsp;&nbsp;├── qatar_test_doc.pdf  
│&nbsp;&nbsp;&nbsp;&nbsp;└── qatar_chunks_embeddings.npz  
├── src/  
│&nbsp;&nbsp;&nbsp;&nbsp;├── app_streamlit.py &nbsp;&nbsp;&nbsp;# Streamlit UI  
│&nbsp;&nbsp;&nbsp;&nbsp;├── ingest.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Builds the vector store  
│&nbsp;&nbsp;&nbsp;&nbsp;├── retriever.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Document retrieval  
│&nbsp;&nbsp;&nbsp;&nbsp;├── qa_chain.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# RAG pipeline  
│&nbsp;&nbsp;&nbsp;&nbsp;├── eval.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Simple evaluation script  
│&nbsp;&nbsp;&nbsp;&nbsp;└── test.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Sanity checks  
├── .env  
├── report.pdf  
├── requirements.txt  
└── README.md  

## Quick start

1. Install dependencies:  
   ```bash
   pip install -r requirements.txt
   ```

2. Add your API key (e.g. OpenAI-compatible) to `.env`:  
   ```bash
   OPENAI_API_KEY=your_key_here
   ```

3. Build or refresh the vector store:  
   ```bash
   python -m src.ingest
   ```

4. Launch the app:  
   ```bash
   streamlit run src/app_streamlit.py
   ```

Then open the URL shown in the terminal and ask questions about the Qatar document.

## Evaluation (optional)

Run the evaluation script to score the RAG pipeline on a small test set:  

```bash
python -m src.eval
```

This prints basic metrics or logs for the predefined questions.