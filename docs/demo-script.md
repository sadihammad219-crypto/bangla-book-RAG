# Demo Video Script

**Project:** Bangla Book RAG Chatbot — *Indira*  
**Recommended duration:** 3–4 minutes  
**Format:** 1920×1080, 30 FPS, MP4  
**Narration:** English narration is suitable for an academic/international portfolio demo; Bengali narration is also acceptable.

## Before Recording

1. Start the Streamlit application and confirm that it opens in the browser.
2. Confirm the `.env` file contains a valid Groq API key. Do not show the `.env` file or reveal the key on screen.
3. Keep VS Code open at the project root so the main files and folders are easy to show.
4. Close unrelated windows, notifications, terminals, and browser tabs.
5. Prepare the five questions below. Ask them live in the Streamlit application and wait for the actual responses.
6. Make sure the source expander is visible after an answer so the chapter citation can be demonstrated.
7. Do not fabricate responses or edit the displayed evaluation results during recording.

## Timed Recording Plan and Narration

### 00:00–00:20 — Introduction

**On screen:** Show the Streamlit chatbot or project title slide.

**Narration:**

> Hello, and welcome to my Bangla Book RAG Chatbot, built around the Bengali novel *Indira* by Bankim Chandra Chattopadhyay. The goal is to answer Bengali questions using the book as the knowledge source and show the chapter that supports each answer.

### 00:20–00:50 — Project Structure and Architecture

**On screen:** Show the VS Code project tree and briefly point to `crawler.py`, `chunker.py`, `embedder.py`, `build_faiss.py`, `retriever.py`, `rag_pipeline.py`, and `app.py`. Then show the architecture diagram in the README or `docs/architecture.md`.

**Narration:**

> The pipeline begins with Bengali Wikisource. I crawled all eight chapter pages and collected 36,058 characters. The text is cleaned and divided into overlapping chunks. The baseline configuration uses 1,000 characters per chunk and 150 characters of overlap, producing 51 chunks.

### 00:50–01:20 — Embeddings and Vector Database

**On screen:** Show the embedding configuration and the `vectorstore` folder. If useful, show the successful output from `embedder.py` or `build_faiss.py`.

**Narration:**

> I used BAAI BGE-M3, a multilingual embedding model, to represent the Bengali text as 1,024-dimensional vectors. These vectors are indexed in FAISS. LangChain connects the vector search to the RAG pipeline, which retrieves the eight most relevant chunks for a question.

### 01:20–02:55 — Five Chatbot Questions

**On screen:** Switch to the live Streamlit app. Type each question, wait for the actual response, and open the source expander. Keep the source chapter and chunk visible briefly.

Use these questions:

1. `ইন্দিরা উনিশ বছর বয়সেও আগে শ্বশুরবাড়িতে থাকেনি কেন?`
2. `ইন্দিরার পিত্রালয় ও শ্বশুরবাড়ির নাম কী, এবং তাদের মধ্যে দূরত্ব কত?`
3. `পা ফুলে গিয়ে ইন্দিরার চলাফেরা কঠিন হলে কে তাকে আশ্রয় দিয়েছিল?`
4. `কৃষ্ণদাস বাবু ইন্দিরাকে কার বাড়িতে পাঠিয়েছিলেন এবং সেখানে ইন্দিরা কী কাজ করতেন?`
5. `ইন্দিরার রক্তের গ্রুপ কী?`

**Narration before the questions:**

> Now I will test the chatbot with questions about the story. After each response, I will open the source details to show the retrieved chapter and passage.

**Narration for the final question:**

> The final question asks for information that is not provided in the novel. The chatbot should decline rather than invent an answer.

**Recording note:** The first four questions are intended to be answerable from the book. The fifth is an out-of-book question. Show the actual generated answer and its displayed sources; do not replace an unexpected answer with a scripted one.

### 02:55–03:25 — Evaluation Results

**On screen:** Open `evaluation/results.json` or show the summary from `python evaluate.py`.

**Narration:**

> I evaluated the system with ten questions: eight answerable questions and two questions whose answers are not in the book. In the recorded final run, retrieval hit rate was 100 percent, chapter-level citation accuracy was 100 percent, and the out-of-book refusal rate was 100 percent. These results apply to this test set, not to every possible question.

### 03:25–03:50 — Bonus Chunking Comparison and Closing

**On screen:** Show `evaluation/chunking_comparison.json` or the comparison table in the README.

**Narration:**

> For the bonus experiment, I compared two chunking configurations. The 1,000-character strategy produced 51 chunks, while the 600-character strategy produced 89. Both achieved an 8-out-of-8 retrieval hit rate on the same answerable test questions. I retained the first strategy because it achieved the same measured result with fewer chunks. Thank you for watching.

## Recording Checklist

- [ ] Show the actual project structure.
- [ ] Explain the full RAG pipeline briefly.
- [ ] Show BGE-M3 and FAISS.
- [ ] Demonstrate five questions in the live Streamlit application.
- [ ] Show chapter/source details for answers.
- [ ] Include one out-of-book question and its actual response.
- [ ] Show the evaluation summary.
- [ ] Show the two-strategy chunking comparison.
- [ ] Keep the final video between 3 and 5 minutes for the assignment.
- [ ] Keep API keys and other secrets hidden.
- [ ] Upload the MP4 to a video host (for example, YouTube as Unlisted) and add the link to `README.md`.
