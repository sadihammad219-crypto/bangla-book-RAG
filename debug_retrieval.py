import json
from pathlib import Path

from rag_pipeline import retriever
retriever.k = 8

questions = {
    "Q04": "পা ফুলে গিয়ে ইন্দিরার চলাফেরা কঠিন হলে কে তাকে আশ্রয় দিয়েছিল?",
    "Q05": "কৃষ্ণদাস বাবু ইন্দিরাকে কার বাড়িতে পাঠিয়েছিলেন এবং সেখানে ইন্দিরা কী কাজ করতেন?",
    "Q06": "ইন্দিরা কেন মহেশপুরে নিজের পিত্রালয়ে ফিরে যেতে পারছিলেন না?",
    "Q07": "ইন্দিরার আট দিনের পরীক্ষার শেষে উপেন্দ্র কী করেছিলেন?"
}

results = []

for question_id, question in questions.items():

    documents = retriever.invoke(question)

    question_results = {
        "id": question_id,
        "question": question,
        "retrieved_chunks": []
    }

    for rank, doc in enumerate(documents, start=1):

        question_results["retrieved_chunks"].append({
            "rank": rank,
            "chapter": doc.metadata["chapter"],
            "chunk_id": doc.metadata["chunk_id"],
            "score": doc.metadata["similarity_score"],
            "text": doc.page_content
        })

    results.append(question_results)

output = Path("evaluation/retrieval_debug.json")
output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("Retrieval debugging completed!")
print("Results saved:", output)