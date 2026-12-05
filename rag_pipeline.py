import os
import json
import re
from unittest import result
import faiss

from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from retriever import BookRetriever, MODEL_NAME, TOP_K


# Load environment variables
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# Load FAISS database
print("Loading FAISS database...")

index = faiss.read_index("vectorstore/indira.index")

with open(
    "vectorstore/indira_metadata.json",
    "r",
    encoding="utf-8"
) as f:
    chunks = json.load(f)


# Load embedding model
print("Loading BGE-M3 model...")

embedding_model = SentenceTransformer(MODEL_NAME, token=os.getenv("HF_TOKEN"))


# Initialize Retriever
retriever = BookRetriever(
    index=index,
    embedding_model=embedding_model,
    chunks=chunks,
    k=TOP_K
)


# Initialize Groq
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=api_key,
    temperature=0.1,
    max_retries=2
)


# RAG Prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        তুমি বাংলা উপন্যাস 'ইন্দিরা'-এর একজন Book Assistant।

        CITATION RULES:

        1. Every factual answer must include a citation.
        2. Use only this exact citation format: [1], [2], [3].
        3. Citation numbers must match the provided SOURCE IDs.
        4. Never invent citation numbers.
        5. Every citation must support the statement.
        6. Place citations immediately after the relevant facts.
        7. If the retrieved context does not contain the answer,
        clearly say that the information was not found.

        BOOK CONTEXT:

        {context}
        """
    ),
    (
        "human",
        "প্রশ্ন: {question}"
    )
])


# Build RAG chain
rag_chain = prompt | llm | StrOutputParser()


def answer_question(question):

    documents = retriever.invoke(question)

    context_parts = []

    sources = []

    for i, doc in enumerate(documents, start=1):

        context_parts.append(
            f"""
            [SOURCE {i}]
            Chapter: {doc.metadata['chapter']}
            Chunk ID: {doc.metadata['chunk_id']}

            Text:
            {doc.page_content}
            """
        )

        sources.append({
            "source_id": i,
            "chapter": doc.metadata["chapter"],
            "chunk_id": doc.metadata["chunk_id"],
            "source_url": doc.metadata.get("source_url", ""),
            "similarity_score": doc.metadata["similarity_score"],
            "text": doc.page_content
        })

    context = "\n\n".join(context_parts)

    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": answer,
        "sources": sources
    }

def main():

    print("\nIndira Book RAG Assistant Ready!")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nYour question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            result = answer_question(question)

            print("\nANSWER:\n")
            print(result["answer"])

            print("\nSOURCES:\n")

            for source in result["sources"]:
                print("Chapter:", source["chapter"])
                print("Chunk:", source["chunk_id"])
        except Exception as e:
            print("Error:", e)


if __name__ == "__main__":
    main()