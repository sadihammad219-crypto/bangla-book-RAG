import json
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


INPUT_FILE = Path("data/raw/indira_book.json")
OUTPUT_FILE = Path("data/processed/indira_chunks.json")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        book = json.load(f)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "।", "?", "!", " ", ""],
        length_function=len,
    )

    all_chunks = []

    for chapter_index, chapter in enumerate(book["chapters"], start=1):
        cleaned_text = clean_text(chapter["text"])

        chapter_chunks = splitter.split_text(cleaned_text)

        for chunk_index, chunk in enumerate(chapter_chunks, start=1):
            all_chunks.append({
                "chunk_id": f"ch{chapter_index:02d}_{chunk_index:03d}",
                "book_title": book["book_title"],
                "chapter": chapter["chapter"],
                "chapter_number": chapter_index,
                "source_url": (
                    chapter.get("source_url")
                    or chapter.get("chapter_url")
                    or chapter.get("url")
                    or ""
                ),
                "chunk_index": chunk_index,
                "text": chunk,
                "character_count": len(chunk),
            })

        print(
            f"{chapter['chapter']}: "
            f"{len(chapter_chunks)} chunks created"
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "book_title": book["book_title"],
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "total_chunks": len(all_chunks),
        "chunks": all_chunks,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\nChunking completed!")
    print("Total chunks:", len(all_chunks))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()