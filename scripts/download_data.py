"""Download Financial PhraseBank v1.0 into data/raw/.

The dataset (Malo et al., 2014) is distributed under CC BY-NC-SA 3.0 and is
not committed to this repository. Official copies live on Hugging Face
(takala/financial_phrasebank) and Kaggle. This script tries the Hugging Face
zip first and falls back to a public GitHub mirror whose files we checked
line-for-line against a second, independent mirror.

Usage:
    python scripts/download_data.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = ["Sentences_50Agree.txt", "Sentences_66Agree.txt",
         "Sentences_75Agree.txt", "Sentences_AllAgree.txt",
         "License.txt", "README.txt"]
HF_ZIP = ("https://huggingface.co/datasets/takala/financial_phrasebank/"
          "resolve/main/data/FinancialPhraseBank-v1.0.zip")
MIRROR = ("https://raw.githubusercontent.com/Utkarsh-Mishra-dev/"
          "Financial-Sentiment-Analysis/main/FinancialPhraseBank-v1.0/")
EXPECTED_LINES = {"Sentences_50Agree.txt": 4846, "Sentences_66Agree.txt": 4217,
                  "Sentences_75Agree.txt": 3453, "Sentences_AllAgree.txt": 2264}


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def from_hf():
    archive = zipfile.ZipFile(io.BytesIO(fetch(HF_ZIP)))
    for name in archive.namelist():
        base = Path(name).name
        if base in FILES:
            (RAW / base).write_bytes(archive.read(name))


def from_mirror():
    for f in FILES:
        (RAW / f).write_bytes(fetch(MIRROR + f))


def check():
    for f, n in EXPECTED_LINES.items():
        lines = (RAW / f).read_bytes().splitlines()
        assert len(lines) == n, f"{f}: expected {n} lines, got {len(lines)}"


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        from_hf()
        check()
        print("downloaded from Hugging Face")
    except Exception as e:  # network blocked, URL moved, etc.
        print(f"Hugging Face download failed ({e!r}); using GitHub mirror",
              file=sys.stderr)
        from_mirror()
        check()
        print("downloaded from GitHub mirror")
    print(f"files in {RAW}")
