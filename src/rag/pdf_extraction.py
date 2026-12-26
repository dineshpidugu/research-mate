import pymupdf
from pathlib import Path
import re


def extract_data(file: str):
    BASE_URL = Path(__file__).resolve().parent.parent /"docs"

    print(BASE_URL)

    pdf = pymupdf.open(BASE_URL / file)
    all_data = []
    for page in pdf:

        text = page.get_text()
        text = text.replace("\u200b", "")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)
        all_data+=[text]
        # print(text,end="\n\n\n")

    return all_data

# print(all_data)

