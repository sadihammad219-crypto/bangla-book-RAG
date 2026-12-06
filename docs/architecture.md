# System Architecture

## Project Overview

**Bangla Book RAG Chatbot — Indira** is a Retrieval-Augmented Generation (RAG) application built around the Bengali prose novel *Indira* by Bankim Chandra Chattopadhyay. A user asks a question in Bengali, the application retrieves relevant passages from the book, and an LLM generates an answer using the retrieved context. The interface also displays chapter-level source information.

The source text is collected from Bengali Wikisource. The implementation uses Python, BGE-M3 embeddings, FAISS, LangChain, Groq, and Streamlit.

## High-Level Architecture

```mermaid
flowchart TD
    A[ Bengali Wikisource<br/>Book index and 8 chapter pages ]
    B[ crawler.py<br/>Requests + BeautifulSoup ]
    C[ data/raw/indira_book.json ]
    D[ chunker.py<br/>Clean text and split chapters ]
    E[ data/processed/indira_chunks.json ]
    F[ embedder.py<br/>BAAI/bge-m3 ]
    G[ Embeddings: 51 x 1024 ]
    H[ build_faiss.py ]
    I[(FAISS index<br/>vectorstore/indira.index)]
    J[ retriever.py<br/>LangChain BookRetriever ]
    K[ User question ]
    L[ BGE-M3 query embedding ]
    M[ FAISS similarity search<br/>Top 8 chunks ]
    N[ Retrieved text + chapter metadata ]
    O[ rag_pipeline.py<br/>Groq: openai/gpt-oss-120b ]
    P[ Grounded answer + source references ]
    Q[ app.py<br/>Streamlit chat UI ]

    A --> B --> C --> D --> E --> F --> G --> H --> I
    K --> Q
    Q --> J
    J --> L --> M
    I --> M
    M --> N --> O --> P --> Q
```

## Ingestion and Indexing

1. **Source collection:** `crawler.py` reads the Bengali Wikisource book page, discovers its chapter subpages, and extracts chapter text. The completed crawl collected all 8 chapter pages and 36,058 characters.
2. **Cleaning and chunking:** `chunker.py` normalizes whitespace and splits each chapter separately. The baseline configuration is 1,000 characters per chunk with 150 characters of overlap. It produced 51 chunks. Chapter metadata is kept with each chunk.
3. **Embedding:** `embedder.py` uses `BAAI/bge-m3` through Sentence Transformers. The generated embedding matrix has shape `(51, 1024)`.
4. **Vector indexing:** `build_faiss.py` creates a FAISS `IndexFlatIP` index from the normalized float32 vectors. The corresponding chunk metadata is saved separately so a retrieved vector can be mapped back to its text and chapter.

## Query-Time RAG Flow

1. The user enters a Bengali question in the Streamlit interface (`app.py`).
2. `rag_pipeline.py` passes the question to the LangChain `BookRetriever` defined in `retriever.py`.
3. The query is embedded with the same BGE-M3 model and normalized.
4. FAISS performs inner-product similarity search over normalized vectors. The configured retriever returns the top 8 chunks.
5. The retrieved passages and their chapter metadata are placed into the prompt context.
6. Groq's `openai/gpt-oss-120b` model generates an answer under instructions to use only the supplied book context, answer in Bengali, cite source IDs, and decline when the context does not contain the answer.
7. Streamlit displays the answer and expandable source details, including chapter, chunk ID, similarity score, and source URL when available.

## Main Components

| Component | File or technology | Responsibility |
|---|---|---|
| Web crawler | `crawler.py` | Collect all chapter subpages from Bengali Wikisource |
| Text processing | `chunker.py` | Clean text and create overlapping chunks |
| Embeddings | `embedder.py`, `BAAI/bge-m3` | Convert Bengali chunks and queries into vectors |
| Vector database | FAISS | Store vectors and perform similarity search |
| Retriever | `retriever.py`, LangChain | Return the most relevant book passages as documents |
| RAG orchestration | `rag_pipeline.py` | Combine retrieval, context, prompt, and LLM response |
| LLM | Groq `openai/gpt-oss-120b` | Generate a context-grounded Bengali answer |
| User interface | `app.py`, Streamlit | Provide the chat experience and display sources |
| Evaluation | `evaluate.py` | Run the 10-question evaluation and save metrics |
| Chunking experiment | `compare_chunking.py` | Compare two chunk-size and overlap configurations |

## Data and Artifact Locations

```text
 data/
 ├── raw/
 │   └── indira_book.json
 └── processed/
     ├── indira_chunks.json
     ├── indira_embeddings.npy
     └── indira_embedding_metadata.json

 vectorstore/
 ├── indira.index
 └── indira_metadata.json

evaluation/
 ├── test_questions.json
 ├── results.json
 └── chunking_comparison.json
```

The FAISS index and embeddings are generated artifacts. They can be rebuilt by rerunning the ingestion and indexing scripts in order.

## Grounding and Citation Notes

- The LLM receives retrieved passages as its book context; it is instructed not to use outside knowledge to answer book questions.
- Retrieved source metadata is preserved so the UI can show chapter-level provenance.
- The application prompt asks the model to refuse when the retrieved context does not contain the answer.
- The evaluation script measures chapter-level retrieval and citation matching against the expected chapters in the test set. These metrics are test-set measurements, not proof that every possible answer or citation is correct.

## Security

Keep real API credentials in a local `.env` file. Commit `.env.example` as a template, but never commit `.env` or real secrets. The project `.gitignore` should exclude `.env`, virtual environments, Python cache files, and other local-only files.
