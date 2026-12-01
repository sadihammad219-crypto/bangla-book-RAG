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

embedding_model = SentenceTransformer(MODEL_NAME)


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

        তোমার নিয়ম:

        1. শুধুমাত্র প্রদত্ত BOOK CONTEXT থেকে উত্তর দেবে।
        2. নিজের সাধারণ জ্ঞান ব্যবহার করবে না।
        3. Context-এ উত্তর না থাকলে অনুমান করবে না।
        4. উত্তর না পাওয়া গেলে বলবে:

        "দুঃখিত, নির্বাচিত বইয়ের প্রাসঙ্গিক অংশে
        এই প্রশ্নের উত্তর পাওয়া যায়নি।"

        5. সব উত্তর বাংলায় দেবে।
        6. প্রতিটি তথ্যের সঙ্গে সংশ্লিষ্ট source ID
        [1], [2] ইত্যাদি উল্লেখ করবে।
        7. কোনো chapter বা ঘটনা বানিয়ে বলবে না।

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