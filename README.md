# Bangla Book RAG Chatbot — ইন্দিরা

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about the Bengali novel **ইন্দিরা (Indira)** by **Bankim Chandra Chattopadhyay**. The application retrieves relevant passages from the book, generates an answer grounded in those passages, and displays chapter-level source information. When the retrieved context does not contain an answer, the assistant is instructed to say that the information was not found in the book.

> **Book:** ইন্দিরা  
> **Author:** বঙ্কিমচন্দ্র চট্টোপাধ্যায় (Bankim Chandra Chattopadhyay)  
> **Source:** [Bengali Wikisource — ইন্দিরা](https://bn.wikisource.org/wiki/ইন্দিরা_(বঙ্কিমচন্দ্র_চট্টোপাধ্যায়,_১৮৭৩))  
> **Corpus:** 8 chapter subpages, 36,058 extracted characters


![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white) ![FAISS](https://img.shields.io/badge/FAISS-1D4ED8?style=flat-square) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

## Project at a glance

| Recorded evaluation | Result |
| :--- | :--- |
| Corpus | **8 Bengali chapters · 51 baseline chunks** |
| Chapter retrieval | **8/8** answerable questions hit an expected chapter |
| Chapter citation | **8/8** answerable questions matched an expected chapter |
| Out-of-book refusal | **2/2** questions refused |

**Explore:** [Architecture](docs/architecture.md) · [Evaluation artifacts](evaluation/) · [Workflow documentation](docs/project-workflow.md) · [Streamlit app](app.py)

These are results on the fixed 10-question evaluation set. They measure chapter-level retrieval, citation and refusal behavior, not universal answer accuracy or sentence-level factual correctness.

## Features

- Crawls the book's chapter subpages from Bengali Wikisource, rather than collecting only the main page.
- Cleans and chunks Bengali text while retaining chapter metadata.
- Generates multilingual embeddings with `BAAI/bge-m3`.
- Stores vectors in a FAISS index and retrieves the top 8 chunks for a question.
- Uses LangChain with Groq-hosted `openai/gpt-oss-120b` to generate answers from retrieved context.
- Shows source chapters and source links in a Streamlit chat interface.
- Includes 10 evaluation questions: 8 answerable questions and 2 out-of-book questions.
- Compares two chunking configurations for the assignment's bonus task.

## RAG Architecture

```text
Bengali Wikisource
       |
       v
crawler.py  ----> data/raw/indira_book.json
       |
       v
chunker.py  ----> data/processed/indira_chunks.json
       |
       v
embedder.py ----> data/processed/indira_embeddings.npy
                  data/processed/indira_embedding_metadata.json
       |
       v
build_faiss.py --> vectorstore/indira.index
                   vectorstore/indira_metadata.json
       |
       v
retriever.py  <---- BGE-M3 query embedding
       |
       v
FAISS top-8 relevant chunks + chapter metadata
       |
       v
rag_pipeline.py ----> Groq LLM answer with source references
       |
       v
app.py (Streamlit chat interface)
```

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python | Project implementation |
| Book source | Bengali Wikisource | Bengali book text and chapter pages |
| Crawling | Requests, BeautifulSoup | Fetch and parse chapter subpages |
| Chunking | LangChain text splitters | Split chapter text into overlapping chunks |
| Embeddings | `BAAI/bge-m3` | Multilingual Bengali text and query embeddings |
| Vector database | FAISS (`faiss-cpu`) | Similarity search over chunk embeddings |
| RAG framework | LangChain | Retriever, prompt and LLM orchestration |
| LLM provider | Groq | Generate grounded answers |
| LLM model | `openai/gpt-oss-120b` | Answer generation |
| UI | Streamlit | Browser-based chatbot |
| Evaluation | Python scripts + JSON | Retrieval, citation, refusal and chunking tests |

## Why BGE-M3?

The source book is written in Bengali, so a default English-only embedding model would be an unsuitable choice. `BAAI/bge-m3` is a multilingual embedding model and produces **1,024-dimensional** dense vectors in this project. The same model is used to embed both book chunks and user questions so they can be compared in the same vector space.

Model card: [BAAI/bge-m3 on Hugging Face](https://huggingface.co/BAAI/bge-m3)

The model is relatively large. The first run downloads its model files, so sufficient disk space, memory and an internet connection are required. The project can run the embedding model on CPU; GPU availability is not required.

## Chunking Configuration

The main RAG corpus uses the following configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 1,000 characters |
| Chunk overlap | 150 characters |
| Separators | Paragraphs, line breaks, Bengali sentence punctuation, spaces |
| Retrieval `top_k` | 8 |

Each chunk retains metadata such as its book title, chapter, chapter number, chunk ID and source URL. Chunks are created chapter by chapter so their original chapter attribution remains available for citations.

## Project Structure

```text
bangla-book-RAG/
├── app.py
├── crawler.py
├── chunker.py
├── embedder.py
├── build_faiss.py
├── retriever.py
├── rag_pipeline.py
├── evaluate.py
├── debug_retrieval.py
├── compare_chunking.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── indira_book.json
│   └── processed/
│       ├── indira_chunks.json
│       ├── indira_embeddings.npy
│       └── indira_embedding_metadata.json
│
├── vectorstore/                  # Generated locally; normally git-ignored
│   ├── indira.index
│   └── indira_metadata.json
│
└── evaluation/
    ├── test_questions.json
    ├── results.json
    ├── retrieval_debug.json       # Diagnostic output
    └── chunking_comparison.json
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/sadihammad219-crypto/bangla-book-RAG.git
cd bangla-book-RAG
```

### 2. Create and activate a virtual environment

**Linux / WSL:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the `sentence-transformers` installation attempts to download large CUDA packages on a CPU-only machine, install a compatible CPU-only PyTorch build from the official PyTorch installation selector first, then install `sentence-transformers`:

[PyTorch — Get Started](https://pytorch.org/get-started/locally/)

### 4. Configure the Groq API key

Create a local `.env` file in the project root using `.env.example` as a template:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get an API key from [Groq Console](https://console.groq.com/keys). Never commit `.env` or expose the API key in source code, screenshots, logs or public repositories. The `.env` file should be ignored by Git; `.env.example` contains placeholders only.

### 5. Build the local FAISS index

The FAISS index is generated locally and may be excluded from Git by `.gitignore`. If the processed chunks and embeddings are present in the repository, build the index with:

```bash
python build_faiss.py
```

This creates:

```text
vectorstore/indira.index
vectorstore/indira_metadata.json
```

To rebuild the complete corpus from the Wikisource source, run the pipeline in order:

```bash
python crawler.py
python chunker.py
python embedder.py
python build_faiss.py
```

The embedding step downloads `BAAI/bge-m3` the first time it is run.

## Run the Chatbot

After creating the `.env` file and building the FAISS index, start Streamlit:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`) in a browser. Ask questions in Bengali about the novel. The chatbot displays its answer and an expandable source section containing retrieved chapter information and source passages/links.

## Evaluation

The evaluation set is stored in `evaluation/test_questions.json` and contains:

- **8 in-book questions** with expected answers and expected chapter information.
- **2 out-of-book questions** to test whether the chatbot refuses to invent information not found in the novel.

Run the evaluation with:

```bash
python evaluate.py
```

The script writes detailed per-question outputs and aggregate metrics to `evaluation/results.json`.

### Latest recorded evaluation

| Metric | Result | Test basis |
|---|---:|---|
| Retrieval hit rate | **100%** | 8/8 answerable questions retrieved at least one chunk from an expected chapter |
| Citation accuracy | **100%** | 8/8 answerable questions had a parsed source reference matching an expected chapter |
| Out-of-book refusal rate | **100%** | 2/2 out-of-book questions were refused |

**Important evaluation note:** These are results on this project's fixed 10-question test set, not a guarantee of 100% accuracy for every possible question. Retrieval hit rate is measured at the chapter level. Citation accuracy checks whether a parsed citation points to an expected chapter; it does not independently prove that every sentence in an answer is fully supported by the cited passage. The refusal test uses the project's configured refusal-phrase checks. More diverse questions and human review are needed for a stronger evaluation.

## Bonus: Chunking Strategy Comparison

The bonus experiment compares two chunking strategies using the same embedding model, the same 8 answerable test questions and `top_k = 8`. It evaluates retrieval hit rate and does not call the LLM.

| Strategy | Chunk size | Overlap | Total chunks | Hits | Hit rate |
|---|---:|---:|---:|---:|---:|
| A (baseline) | 1,000 | 150 | 51 | 8/8 | **100%** |
| B (alternative) | 600 | 100 | 89 | 8/8 | **100%** |

Both strategies achieved the same hit rate on this small test set. Strategy A creates fewer chunks, so it is retained as the project's main configuration; this result alone does not establish that it is universally better.

Run the comparison with:

```bash
python compare_chunking.py
```

The detailed output is saved to `evaluation/chunking_comparison.json`.

## Security and Notes

- Keep API credentials in `.env`; never push real secrets to GitHub.
- `.env.example` is a template and must not contain real credentials.
- The FAISS index is a generated artifact and can be rebuilt from the processed embeddings and metadata.
- The application is an educational RAG project, not a guarantee of authoritative interpretation of the book.
- The book text is collected from Bengali Wikisource. Refer to the source page for source and reuse information.

## Local demo walkthrough

A public demo video is not currently included. Follow this walkthrough to review the application:

1. Show the project and the Bengali Wikisource book source.
2. Briefly explain crawling, chunking, embeddings and FAISS.
3. Run the Streamlit chatbot and ask five questions.
4. Show chapter-level sources for answers.
5. Ask one question whose answer is not in the book and show the refusal behavior.

---

**Project:** Bangla Book Knowledge Base Chatbot with Vector DB  
**Book:** ইন্দিরা — বঙ্কিমচন্দ্র চট্টোপাধ্যায়


---

**Hammad Sadi** · [GitHub portfolio](https://github.com/sadihammad219-crypto) · [LinkedIn](https://www.linkedin.com/in/hammad-sadi-7a44993ba/)
