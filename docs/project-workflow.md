# Project Workflow

This document records the end-to-end development workflow for the **Bangla Book RAG Chatbot — Indira** project.

## 1. Book Selection and Source

- **Book:** *ইন্দিরা* (*Indira*)
- **Author:** Bankim Chandra Chattopadhyay
- **Source:** Bengali Wikisource
- **Scope:** The complete prose book, collected through its 8 chapter subpages
- **Source text collected:** 36,058 characters

The book was selected after checking the class shared sheet to avoid duplicate book choices.

## 2. Environment Setup

Create and activate the Python environment used for the project, then install the dependencies listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

Create a local `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Do not commit `.env`. Use `.env.example` to document required environment variables without including real credentials.

## 3. Data Ingestion

Run the crawler from the project root:

```bash
python crawler.py
```

The completed crawl reported:

- 8 chapter pages found and collected
- 36,058 total characters
- Output: `data/raw/indira_book.json`

Check that each chapter is present and that the extracted text is readable before proceeding.

## 4. Text Cleaning and Chunking

Install the text-splitting dependency if it is not already present, then run:

```bash
python chunker.py
```

Baseline configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 1,000 characters |
| Chunk overlap | 150 characters |
| Chapters | 8 |
| Chunks created | 51 |

Output: `data/processed/indira_chunks.json`.

The chapter is kept as metadata for each chunk so the application can attribute retrieved content to its chapter.

## 5. Embedding Generation

Run:

```bash
python embedder.py
```

The embedding model is `BAAI/bge-m3`, used through Sentence Transformers. The model generated a 1,024-dimensional vector for each of the 51 chunks.

Outputs:

- `data/processed/indira_embeddings.npy`
- `data/processed/indira_embedding_metadata.json`

The model is multilingual and is used here as a candidate for semantic retrieval over Bengali text. The project evaluates its retrieval behavior using the supplied test set.

## 6. FAISS Index Creation

Run:

```bash
python build_faiss.py
```

The script validates that the number of vectors matches the number of chunks, creates a FAISS `IndexFlatIP` index using normalized vectors, and saves the index and chunk metadata.

Outputs:

- `vectorstore/indira.index`
- `vectorstore/indira_metadata.json`

## 7. Retriever and RAG Pipeline

The query-time path is implemented in:

- `retriever.py` — embeds the user query with BGE-M3 and retrieves the top 8 chunks from FAISS through a LangChain retriever.
- `rag_pipeline.py` — builds the context from retrieved chunks and calls Groq's `openai/gpt-oss-120b` model to generate an answer.

The prompt instructs the model to answer in Bengali using only the supplied book context, include source references, and say when the retrieved context does not contain the answer.

## 8. Streamlit Application

Start the chatbot with:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Ask questions in Bengali. Use the source expander to inspect the retrieved chapter, chunk ID, similarity score, passage, and source URL when present.

## 9. Evaluation

The evaluation dataset is stored in `evaluation/test_questions.json` and contains 10 test questions: 8 answerable questions and 2 out-of-book questions.

Run:

```bash
python evaluate.py
```

The reported final run was:

| Metric | Result |
|---|---:|
| Retrieval hit rate | 100% (8/8 answerable questions) |
| Chapter-level citation accuracy | 100% (8/8 answerable questions) |
| Out-of-book refusal rate | 100% (2/2 out-of-book questions) |

The values above describe the recorded 10-question test set only. They should not be interpreted as a guarantee for every possible question.

Detailed output is saved to `evaluation/results.json`.

## 10. Bonus: Chunking Strategy Comparison

Run:

```bash
python compare_chunking.py
```

The comparison re-embeds the book chunks for each strategy and evaluates the same 8 answerable questions with top-8 retrieval. It does not call the Groq LLM.

| Strategy | Chunk size | Overlap | Chunks | Hits | Hit rate |
|---|---:|---:|---:|---:|---:|
| A (baseline) | 1,000 | 150 | 51 | 8/8 | 100% |
| B (alternative) | 600 | 100 | 89 | 8/8 | 100% |

Both strategies reached the same measured hit rate on this test set. Strategy A produced fewer chunks, so it is retained as the baseline configuration for this project. This small experiment does not establish that the two strategies will perform equally on other datasets or questions.

Output: `evaluation/chunking_comparison.json`.

## 11. Suggested Rebuild Order

If the raw data and generated artifacts need to be rebuilt, run the scripts in this order:

```bash
python crawler.py
python chunker.py
python embedder.py
python build_faiss.py
streamlit run app.py
```

Run evaluation separately when needed:

```bash
python evaluate.py
python compare_chunking.py
```

## 12. Git and Repository Hygiene

Commit meaningful source code, test cases, documentation, and final evaluation artifacts. Do not commit:

- `.env` or real API credentials
- `.venv/` or another virtual environment
- `__pycache__/` or `*.pyc`
- temporary diagnostic output unless it is intentionally included as part of the report

Keep `README.md` as the repository landing page and link to the detailed documents in `docs/`.
