import re
from pathlib import Path

import pymupdf

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


def extract_pages(file_name: str) -> list[str]:
    with pymupdf.open(DOCS_DIR / file_name) as document:
        return [
            re.sub(r"\s+", " ", page.get_text().replace("\u200b", ""))
            for page in document
        ]
