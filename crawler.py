"""Crawl all chapter subpages of Indira from Bengali Wikisource.

Run:
    python crawler.py

The script saves a UTF-8 JSON file at data/raw/indira_book.json.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

BOOK_TITLE = "ইন্দিরা"
AUTHOR = "বঙ্কিমচন্দ্র চট্টোপাধ্যায়"
PUBLICATION_YEAR = 1873

BOOK_URL = (
    "https://bn.wikisource.org/wiki/"
    "ইন্দিরা_(বঙ্কিমচন্দ্র_চট্টোপাধ্যায়,_১৮৭৩)"
)
BASE_URL = "https://bn.wikisource.org"
EXPECTED_CHAPTER_COUNT = 8

CHAPTER_ORDER = [
    "প্রথম পরিচ্ছেদ",
    "দ্বিতীয় পরিচ্ছেদ",
    "তৃতীয় পরিচ্ছেদ",
    "চতুর্থ পরিচ্ছেদ",
    "পঞ্চম পরিচ্ছেদ",
    "ষষ্ঠ পরিচ্ছেদ",
    "সপ্তম পরিচ্ছেদ",
    "অষ্টম পরিচ্ছেদ",
]

OUTPUT_PATH = Path("data/raw/indira_book.json")

HEADERS = {
    # Identify the script clearly and avoid looking like an anonymous scraper.
    "User-Agent": "BanglaBookRAGStudentProject/1.0 (educational use)",
    "Accept-Language": "bn,en;q=0.8",
}


def fetch_soup(session: requests.Session, url: str) -> BeautifulSoup:
    """Download a Wikisource page and return parsed HTML."""
    response = session.get(url, timeout=30)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "utf-8"
    return BeautifulSoup(response.text, "html.parser")


def find_chapter_links(main_soup: BeautifulSoup) -> list[dict[str, str]]:
    """Find only the chapter subpages linked from the book's contents page."""
    content = main_soup.select_one("#mw-content-text .mw-parser-output")
    if content is None:
        raise RuntimeError("Could not find the main Wikisource content area.")

    main_path = unquote(urlparse(BOOK_URL).path).rstrip("/")
    chapter_prefix = main_path + "/"
    found: dict[str, str] = {}

    for anchor in content.select("a[href]"):
        label = anchor.get_text(" ", strip=True)
        if label not in CHAPTER_ORDER:
            continue

        absolute_url = urljoin(BASE_URL, anchor["href"])
        linked_path = unquote(urlparse(absolute_url).path)
        if not linked_path.startswith(chapter_prefix):
            continue

        found[label] = absolute_url

    chapters = [
        {"chapter": title, "url": found[title]}
        for title in CHAPTER_ORDER
        if title in found
    ]

    if len(chapters) != EXPECTED_CHAPTER_COUNT:
        missing = [title for title in CHAPTER_ORDER if title not in found]
        raise RuntimeError(
            f"Expected {EXPECTED_CHAPTER_COUNT} chapter links, found {len(chapters)}. "
            f"Missing: {', '.join(missing) or 'none'}"
        )

    return chapters

def clean_block_text(text: str) -> str:
    """Normalize whitespace without joining separate paragraphs together."""
    text = text.replace("\u200b", " ").replace("\xa0", " ")
    text = re.sub(r"[\t\r\f\v ]+", " ", text)
    return text.strip()


def extract_chapter_text(soup: BeautifulSoup, chapter_title: str) -> str:
    """Extract prose paragraphs/headings while removing Wikisource navigation."""
    content = soup.select_one("#mw-content-text .mw-parser-output")
    if content is None:
        raise RuntimeError(f"Could not find content area for {chapter_title}.")

    # Remove page chrome, navigation, edit controls, and non-book media.
    removable_selectors = [
        "script",
        "style",
        "noscript",
        "figure",
        ".mw-editsection",
        ".noprint",
        ".ws-noexport",
        ".metadata",
        ".catlinks",
        ".mw-jump-link",
        ".thumb",
        ".gallery",
        ".mw-empty-elt",
        "nav",
        "[role='navigation']",
    ]
    for selector in removable_selectors:
        for node in content.select(selector):
            node.decompose()

# Book prose is normally contained in paragraphs. Headings are kept too.
    blocks: list[str] = []
    for node in content.find_all(["h2", "h3", "h4", "p", "blockquote"]):
        if not isinstance(node, Tag):
            continue
        block = clean_block_text(node.get_text(" ", strip=True))
        if not block:
            continue

        # Remove page-template details, but retain the actual chapter heading
        # (which usually has a Bengali full stop, e.g. "প্রথম পরিচ্ছেদ।").
        if block in {BOOK_TITLE, AUTHOR, f"{BOOK_TITLE}{AUTHOR}"}:
            continue
        if block.startswith("১৮৭৩ (পৃ."):
            continue
        if block in {"◄", "►", "* * *"}:
            continue

        blocks.append(block)

    # Fallback for a page whose prose is not wrapped in paragraph tags.
    text = "\n\n".join(blocks).strip()
    if len(text) < 300:
        fallback = content.get_text("\n", strip=True)
        fallback_lines = [
            clean_block_text(line)
            for line in fallback.splitlines()
            if clean_block_text(line)
        ]
        fallback_lines = [
            line
            for line in fallback_lines
            if line not in {BOOK_TITLE, AUTHOR, "◄", "►", "* * *"}
            and not line.startswith("১৮৭৩ (পৃ.")
        ]
        text = "\n\n".join(fallback_lines).strip()

    if len(text) < 300:
        raise RuntimeError(
            f"Extracted only {len(text)} characters from {chapter_title}; "
            "please inspect the page before using this data."
        )

    return text

def main() -> None:
    session = requests.Session()
    session.headers.update(HEADERS)

    print(f"Opening book page: {BOOK_URL}")
    main_soup = fetch_soup(session, BOOK_URL)
    chapters = find_chapter_links(main_soup)
    print(f"Found {len(chapters)} chapter pages.\n")

    records: list[dict[str, Any]] = []

    for index, chapter in enumerate(chapters, start=1):
        title = chapter["chapter"]
        url = chapter["url"]
        print(f"[{index}/{len(chapters)}] Downloading: {title}")

        chapter_soup = fetch_soup(session, url)
        chapter_text = extract_chapter_text(chapter_soup, title)

        records.append(
            {
                "book_title": BOOK_TITLE,
                "author": AUTHOR,
                "publication_year": PUBLICATION_YEAR,
                "chapter": title,
                "chapter_number": index,
                "source_url": url,
                "text": chapter_text,
                "character_count": len(chapter_text),
            }
        )
        print(f"    Extracted {len(chapter_text):,} characters")

        # Be considerate to Wikimedia servers.
        if index < len(chapters):
            time.sleep(1.0)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_data = {
        "book_title": BOOK_TITLE,
        "author": AUTHOR,
        "publication_year": PUBLICATION_YEAR,
        "book_source_url": BOOK_URL,
        "crawled_at_utc": datetime.now(timezone.utc).isoformat(),
        "chapter_count": len(records),
        "total_characters": sum(item["character_count"] for item in records),
        "chapters": records,
    }

    OUTPUT_PATH.write_text(
        json.dumps(output_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nCrawling completed successfully.")
    print(f"Chapters saved: {len(records)}/{EXPECTED_CHAPTER_COUNT}")
    print(f"Total characters: {output_data['total_characters']:,}")
    print(f"Output: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
