import json
import faiss
import numpy as np

from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict


# Configuration
MODEL_NAME = "BAAI/bge-m3"
TOP_K = 4

INDEX_FILE = Path("vectorstore/indira.index")
METADATA_FILE = Path("vectorstore/indira_metadata.json")


# Custom LangChain FAISS Retriever
class BookRetriever(BaseRetriever):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: Any
    embedding_model: Any
    chunks: list[dict]
    k: int = 4

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any
    ) -> list[Document]:

        # Convert question into vector
        query_vector = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_vector = np.ascontiguousarray(
            query_vector,
            dtype=np.float32
        )

        # Search FAISS
        scores, indices = self.index.search(
            query_vector,
            self.k
        )

        documents = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            chunk = self.chunks[idx]

            document = Document(
                page_content=chunk["text"],
                metadata={
                    "chunk_id": chunk["chunk_id"],
                    "chapter": chunk["chapter"],
                    "chapter_number": chunk["chapter_number"],
                    "source_url": chunk.get("source_url", ""),
                    "similarity_score": float(score)
                }
            )

            documents.append(document)

        return documents


def main():

    print("Loading FAISS index...")

    index = faiss.read_index(str(INDEX_FILE))

    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    assert index.ntotal == len(chunks), "Vector/metadata mismatch!"

    print("Loading BGE-M3 model...")

    model = SentenceTransformer(MODEL_NAME)

    retriever = BookRetriever(
        index=index,
        embedding_model=model,
        chunks=chunks,
        k=TOP_K
    )

    print("\nBangla Book Retriever Ready!")
    print("Book: ইন্দিরা")
    print("Type 'exit' to quit.\n")

    while True:

        query = input("তোমার প্রশ্ন:  ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = retriever.invoke(query)

        print("\n--- Retrieved Results ---")

        for i, doc in enumerate(results, start=1):

            print(f"\nResult {i}")
            print("Chapter:", doc.metadata["chapter"])
            print("Chunk ID:", doc.metadata["chunk_id"])
            print(
                "Similarity:",
                round(doc.metadata["similarity_score"], 4)
            )
            print("Source:", doc.metadata["source_url"])
            print("Text:", doc.page_content[:500])
            print("-" * 60)


if __name__ == "__main__":
    main()