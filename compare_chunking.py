import json
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Configuration
MODEL_NAME = "BAAI/bge-m3"
TOP_K = 8

BOOK_FILE = Path("data/raw/indira_book.json")
TEST_FILE = Path("evaluation/test_questions.json")
OUTPUT_FILE = Path("evaluation/chunking_comparison.json")


STRATEGIES = [
    {"name": "Strategy A", "chunk_size": 1000, "overlap": 150},
    {"name": "Strategy B", "chunk_size": 600, "overlap": 100},
]


def clean_text(text):
    import re

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def create_chunks(book, chunk_size, overlap):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "।", "?", "!", " ", ""],
        length_function=len,
    )

    chunks = []

    for chapter_number, chapter in enumerate(
        book["chapters"], start=1
    ):
        text = clean_text(chapter["text"])

        pieces = splitter.split_text(text)

        for chunk_index, piece in enumerate(pieces, start=1):

            chunks.append({
                "chunk_id": f"ch{chapter_number:02d}_{chunk_index:03d}",
                "chapter": chapter["chapter"],
                "text": piece,
            })

    return chunks


def run_strategy(strategy, book, questions, model, query_vectors):

    print(f"\nRunning {strategy['name']}...")

    chunks = create_chunks(
        book,
        strategy["chunk_size"],
        strategy["overlap"],
    )

    print("Total chunks:", len(chunks))

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=4,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.ascontiguousarray(
        embeddings, dtype=np.float32
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    scores, indices = index.search(
        query_vectors,
        min(TOP_K, len(chunks)),
    )

    hits = 0
    question_results = []

    for i, question in enumerate(questions):

        expected = question["expected_chapter"]

        retrieved = [
            chunks[idx]["chapter"]
            for idx in indices[i]
            if idx >= 0
        ]

        hit = any(
            chapter in retrieved
            for chapter in expected
        )

        if hit:
            hits += 1

        question_results.append({
            "id": question["id"],
            "question": question["question"],
            "expected_chapters": expected,
            "retrieved_chapters": retrieved,
            "hit": hit,
        })

        print(
            f"{question['id']}: "
            f"{'HIT' if hit else 'MISS'}"
        )

    hit_rate = hits / len(questions) * 100

    return {
        "strategy": strategy["name"],
        "chunk_size": strategy["chunk_size"],
        "overlap": strategy["overlap"],
        "total_chunks": len(chunks),
        "hits": hits,
        "total_questions": len(questions),
        "hit_rate": round(hit_rate, 2),
        "questions": question_results,
    }


def main():

    with open(BOOK_FILE, "r", encoding="utf-8") as f:
        book = json.load(f)

    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    questions = [
        q for q in test_data["tests"]
        if q["should_answer"]
    ]

    print("Loading BGE-M3...")
    model = SentenceTransformer(MODEL_NAME)

    print("Embedding test questions...")

    query_vectors = model.encode(
        [q["question"] for q in questions],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    query_vectors = np.ascontiguousarray(
        query_vectors, dtype=np.float32
    )

    results = []

    for strategy in STRATEGIES:

        result = run_strategy(
            strategy,
            book,
            questions,
            model,
            query_vectors,
        )

        results.append(result)

    comparison = {
        "embedding_model": MODEL_NAME,
        "top_k": TOP_K,
        "answerable_questions": len(questions),
        "strategies": results,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            comparison,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n========== CHUNKING COMPARISON ==========")

    for result in results:
        print(
            result["strategy"],
            "| Chunks:", result["total_chunks"],
            "| Hit Rate:", result["hit_rate"], "%"
        )

    print("\nResults saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()