# Qatar RAG Q&A System

A sophisticated Retrieval-Augmented Generation (RAG) system for question-answering over Qatar-related documents. This project demonstrates an end-to-end implementation of RAG architecture using a local Chroma vector database and LLM backend for accurate, context-aware responses.

## Overview

This system ingests PDF documents about Qatar, builds a vector knowledge base using embeddings, and enables users to ask questions that are answered by retrieving relevant document chunks and using an LLM to generate accurate responses.

**Key Capabilities:**
- Extract and chunk Qatar PDF documents
- Build a local vector store with Chroma DB
- Retrieve relevant context for user queries
- Generate accurate answers using LLM
- Simple evaluation framework for Q&A quality

## Tech Stack

- **Vector Database**: Chroma DB (local, lightweight)
- **Embeddings**: Sentence transformers or OpenAI embeddings
- **LLM Backend**: OpenAI API or compatible service
- **Framework**: LangChain (for RAG pipeline orchestration)
- **UI**: Streamlit (for interactive interface)
- **Language**: Python 3.8+

## Project Structure

```
qatar-rag-qa/
├── chroma_db/                  # Local Chroma vector database (auto-created)
├── data/
│   ├── qatar_test_doc.pdf       # Source PDF document
│   └── qatar_chunks_embeddings.npz # Pre-computed embeddings (optional)
├── src/
│   ├── app_streamlit.py         # Streamlit web UI
│   ├── ingest.py                # Builds the vector database
│   ├── retriever.py             # Document retrieval logic
│   ├── qa_chain.py              # RAG pipeline orchestration
│   ├── eval.py                  # Evaluation metrics & validation
│   └── test.py                  # Sanity checks & unit tests
├── .env                        # Environment variables (API keys)
├── requirements.txt            # Python dependencies
├── report.pdf                 # Project documentation/report
└── README.md                  # This file
```

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager
- An API key for a language model provider (OpenAI recommended)

### Step-by-Step Installation

1. **Clone the repository:**
```bash
git clone https://github.com/BlxrryFxce17/qatar-rag-qa.git
cd qatar-rag-qa
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv

# On Linux/macOS:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Configure environment variables:**

Create or update your `.env` file with your API credentials:
```
OPENAI_API_KEY=your_openai_api_key_here
CHROMA_DB_PATH=./chroma_db
```

## Quick Start

### 1. Build the Vector Database

Ingest the Qatar document and build the vector store:
```bash
python -m src.ingest
```

This script:
- Loads the PDF from `data/qatar_test_doc.pdf`
- Splits it into chunks
- Generates embeddings for each chunk
- Stores them in the local Chroma database

### 2. Launch the Interactive Application

Start the Streamlit web interface:
```bash
streamlit run src/app_streamlit.py
```

Then open your browser and navigate to the URL displayed (typically `http://localhost:8501`).

### 3. Ask Questions

Type your question about Qatar in the text input. The system will:
1. Retrieve relevant document chunks
2. Pass them to the LLM along with your question
3. Return a comprehensive answer with source references

## Running Evaluations

To evaluate the RAG system's performance on a predefined test set:

```bash
python -m src.eval
```

This generates metrics such as:
- Answer relevance scores
- Context retrieval accuracy
- Token usage statistics

## System Architecture

```
User Query
    ↓
Retriever (Chroma DB)
    ↓
Retrieved Context Chunks
    ↓
RAG Chain (LangChain)
    ↓
LLM (OpenAI API)
    ↓
Generated Answer
```

## Configuration

### Embeddings

You can configure different embedding models in `qa_chain.py`:
- OpenAI embeddings (recommended)
- Hugging Face sentence transformers
- Local embedding models

### LLM Settings

Adjust LLM parameters:
- `temperature`: Controls randomness (0-1)
- `max_tokens`: Limits response length
- `top_p`: Nucleus sampling parameter

## Troubleshooting

**Issue: "API key not found"**
- Ensure your `.env` file is in the project root
- Verify your API key is correct
- Check that the `.env` file is not in `.gitignore`

**Issue: "No documents retrieved"**
- Ensure the vector database was built: `python -m src.ingest`
- Check that the PDF file exists in `data/`
- Verify Chroma DB directory has been created

**Issue: Low answer quality**
- Try adjusting the retrieval parameters (chunk size, overlap)
- Ensure the document is relevant to your questions
- Experiment with different embedding models

## Future Enhancements

- [ ] Multi-document support
- [ ] Streaming responses
- [ ] Query expansion techniques
- [ ] Caching for faster responses
- [ ] Web API (FastAPI)
- [ ] Docker containerization
- [ ] Advanced RAG techniques (HyDE, Metadata filtering)
- [ ] Performance analytics dashboard

## Performance Metrics

The system tracks:
- Retrieval latency
- LLM response time
- Token usage and costs
- Answer relevance scores

## Contributing

Contributions are welcome! Please feel free to:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## License

This project is for educational and research purposes. See LICENSE file for details.

## Author

Created by Akash Verma (BlxrryFxce17)

## Support & Contact

For issues, questions, or suggestions, please open an issue on GitHub or contact the author.

---

**Happy exploring Qatar with AI!** 🆮🇪
