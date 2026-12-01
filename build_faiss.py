import json
import numpy as np
import faiss

from pathlib import Path


# File paths
EMBEDDINGS_FILE = Path(
    "data/processed/indira_embeddings.npy"
)

CHUNKS_FILE = Path(
    "data/processed/indira_chunks.json"
)

VECTORSTORE_DIR = Path("vectorstore")

INDEX_FILE = VECTORSTORE_DIR / "indira.index"
METADATA_FILE = VECTORSTORE_DIR / "indira_metadata.json"


def main():

    # Load embeddings
    print("Loading embeddings...")

    embeddings = np.load(EMBEDDINGS_FILE)

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    # Load chunks
    print("Loading chunk metadata...")

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = data["chunks"]

    # Validate
    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks, "
            f"{embeddings.shape[0]} embeddings"
        )

    dimension = embeddings.shape[1]

    print("Total vectors:", len(embeddings))
    print("Vector dimension:", dimension)

    # Create FAISS index
    print("\nCreating FAISS index...")

    index = faiss.IndexFlatIP(dimension)

    # Add embeddings
    index.add(embeddings)

    # Save index and associated chunk metadata
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_FILE))

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    # Test search
    print("\nTesting similarity search...")

    scores, indices = index.search(
        embeddings[:1],
        k=min(3, index.ntotal)
    )

    for score, idx in zip(scores[0], indices[0]):
        chunk = chunks[idx]

        print(
            f"Score: {score:.4f} | "
            f"Chapter: {chunk['chapter']} | "
            f"Chunk: {chunk['chunk_id']}"
        )

    print("\nFAISS database created successfully!")
    print("Total indexed vectors:", index.ntotal)
    print("Index saved:", INDEX_FILE)
    print("Metadata saved:", METADATA_FILE)


if __name__ == "__main__":
    main()