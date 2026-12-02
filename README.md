# RAG Study Assistant

A local-first Retrieval-Augmented Generation (RAG) study assistant built with **Streamlit, LangChain, ChromaDB, Ollama, and Google Gemini**.
It answers questions strictly from your study documents with inline citation verification, compares grounded RAG answers against baseline/cloud models, and includes an evaluation suite for retrieval and response quality.

## Key Features

- **Multi-Format Document Ingestion:** Parses `.pdf`, `.docx`, `.txt`, `.html`, and timestamped `.transcript.txt` files while preserving source metadata (file name, page number, or timestamp).
- **Persistent Vector Search:** Uses **ChromaDB** and `nomic-embed-text` embeddings with corpus/chunk fingerprinting to reuse unchanged indexes in `storage/chroma/`.
- **Citation & Quote Verification:** Extracts source references and verifies that cited source IDs belong to retrieved chunks and that quoted passages match the underlying text.
- **Model Comparison:** Supports side-by-side comparison between grounded RAG answers and ungrounded LLM responses, plus configurable **Google Gemini** integration (`gemini-3.5-flash-lite` by default via `.env`).
- **Evaluation & Retrieval Experiments:** Runs benchmark questions from `Documents/evaluation.json`, tracks keyword/abstention checks, measures expected-source recall across chunking configurations (`400/50` vs `800/100`), and exports JSON reports.

## Structure

    app.py              Streamlit web interface (Knowledge Base, Chat, Evaluation)
    rag/config.py       Environment loading (.env), model names, default parameters, and paths
    rag/loader.py       File readers, metadata extraction, and text chunking
    rag/database.py     Embedding generation and ChromaDB index creation/reuse
    rag/rag_chain.py    RAG prompting, citation verification, and model comparison
    rag/evaluation.py   Reference evaluation checks and retrieval experiments
    rag/__init__.py     Python package marker
    Documents/          Five RAG study documents and evaluation.json benchmark
    storage/chroma/     Generated local vector database (ignored by Git)
    .env.example        Template for environment variables
    requirements.txt    Direct Python dependencies
    Start RAG.command   Optional macOS launcher

## Installation & Setup

Install **Python 3.12** and **[Ollama](https://ollama.com/download)**, then open a terminal in the project folder.

### Windows (PowerShell)

    py -3.12 -m pip install --user -r requirements.txt
    ollama pull llama3.2:3b
    ollama pull nomic-embed-text

### macOS / Linux

    python3.12 -m pip install --user --break-system-packages -r requirements.txt
    ollama pull llama3.2:3b
    ollama pull nomic-embed-text

### Environment Configuration (`.env`)

Copy `.env.example` to `.env` in the project root and configure your API key and default model:

    GEMINI_API_KEY=your_gemini_api_key_here
    GEMINI_MODEL=gemini-3.5-flash-lite

*(Both `.env` and `storage/` are excluded in `.gitignore` so API keys and local vector indexes are never committed.)*

## Running the App

Start Streamlit from the project root:

    py -3.12 -m streamlit run app.py --server.port 8501

Open `http://localhost:8501` in your browser (or double-click `Start RAG.command` on macOS). Keep Ollama running in the background for local embeddings and inference.

## Documents and Demo

The `Documents/` folder includes a multi-format RAG corpus (PDF fundamentals, TXT embeddings/search, DOCX vector databases, an HTML workshop guide, and a timestamped workshop transcript):

1. Open **Knowledge Base → Project documents → Build index**.
2. In **Chat**, test the questions below and inspect the retrieved sources and verified quotations:

| Question | Expected content |
|---|---|
| What is Retrieval-Augmented Generation? | Retrieval of external knowledge plus answer generation |
| What are embeddings? | Numerical vectors representing meaning |
| Which index structure is used by ChromaDB? | HNSW (DOCX source) |
| Should documents and questions use the same embedding model? | Yes, the same model |
| What is the evaluation checklist called in the RAG Workshop HTML article? | CHECK-RAG-01 |
| What review code is announced in the RAG workshop transcript? | REVIEW-42 |
| What is the capital of France? | Abstain: not in the documents |
| Who won the 2018 FIFA World Cup? | Abstain: not in the documents |

## Pipeline & Controls

- **Indexing:** `Files → extracted text → overlapping chunks → nomic-embed-text → ChromaDB`
- **Querying:** `Question → embedding → top-k nearest chunks → distance filter → grounded prompt → verified citations`
- **Defaults:** Chunk size **600 characters**, overlap **100**, `top-k` **3** (adjustable from 1 to 4).
- **Experiments:** Compares `400/50` and `800/100` chunking setups using expected-source recall without overwriting the active chat index.

## Evaluation & Limitations

- **Distance Cutoff:** ChromaDB uses squared Euclidean (L2) distance (`MAX_DISTANCE = 1.0` in `rag/config.py`). If no chunks pass the threshold, the system abstains rather than hallucinating.
- **Citation Verification:** Source IDs must exist in retrieved evidence, and non-empty quotes must appear in their source chunk after whitespace normalization. Quote presence verifies textual grounding, not logical entailment.
- **Keyword Checks & Manual Review:** Automated checks match expected terms/abstentions via case-insensitive word boundaries and are paired with manual scoring for answer correctness and claim support, exportable as JSON.
- **Input Limits:** Supports PDF, DOCX, HTML, UTF-8 TXT, and `.transcript.txt` (`[00:15]` cues) up to 15 files / 20 MB total. Scanned PDFs require external OCR.