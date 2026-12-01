import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Configuration
MODEL_NAME = "BAAI/bge-m3"

INPUT_FILE = Path("data/processed/indira_chunks.json")
OUTPUT_FILE = Path("data/processed/indira_embeddings.npy")
METADATA_FILE = Path("data/processed/indira_embedding_metadata.json")


def main():

    # Load chunks
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = data["chunks"]
    texts = [chunk["text"] for chunk in chunks]

    print(f"Total chunks: {len(texts)}")

    # Load embedding model
    print(f"\nLoading model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Model loaded!")
    print("Device:", model.device)

    # Generate embeddings
    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=4,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Save embeddings
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    np.save(OUTPUT_FILE, embeddings)

    # Save metadata
    metadata = {
        "model_name": MODEL_NAME,
        "total_chunks": len(chunks),
        "embedding_dimension": int(embeddings.shape[1]),
        "normalized": True,
        "chunks": [
            {
                "vector_index": i,
                "chunk_id": chunk["chunk_id"],
                "chapter": chunk["chapter"],
                "chapter_number": chunk["chapter_number"]
            }
            for i, chunk in enumerate(chunks)
        ]
    }

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\nEmbedding completed!")
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimension:", embeddings.shape[1])
    print("Saved:", OUTPUT_FILE)
    print("Metadata:", METADATA_FILE)


if __name__ == "__main__":
    main()