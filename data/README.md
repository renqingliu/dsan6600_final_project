# Data

## Financial PhraseBank v1.0

* **Authors:** Malo, Sinha, Korhonen, Wallenius, Takala (Aalto University School of Business), 2014
* **License:** CC BY-NC-SA 3.0 (non-commercial use with attribution, share-alike)
* **Size:** 4,846 sentences in the 50%-agreement file; 4,836 after removing duplicates
* **Official copies:** Hugging Face `takala/financial_phrasebank`, Kaggle
  ("Sentiment Analysis for Financial News"), and the authors' ResearchGate page

The raw text is **not** committed to this repository because of the license.

## How to get it

```bash
python scripts/download_data.py
```

This writes the six files of the original release into `data/raw/`:

| File | Sentences | Meaning |
|---|---|---|
| `Sentences_50Agree.txt` | 4,846 | at least 50% of annotators agreed (**used for training**) |
| `Sentences_66Agree.txt` | 4,217 | at least 66% agreed |
| `Sentences_75Agree.txt` | 3,453 | at least 75% agreed |
| `Sentences_AllAgree.txt` | 2,264 | all annotators agreed |
| `License.txt`, `README.txt` | | original license and documentation |

Each line is `sentence@label`, in Latin-1 encoding with Windows line endings. Each file
is a strict subset of the one above it, which is how we assign each sentence an
agreement tier.

The script tries the Hugging Face copy first and falls back to a public GitHub mirror
(`Utkarsh-Mishra-dev/Financial-Sentiment-Analysis`). We checked the mirror line-for-line
against a second independent mirror, and the script verifies the line count of every
file. If both downloads fail, download the dataset manually from any official source and
place the four `Sentences_*.txt` files in `data/raw/`.

## Files committed here

| File | What it is |
|---|---|
| `splits.csv` | `id,split`. The fixed train/val/test assignment. `id` is the 0-based line number in `Sentences_50Agree.txt`. Contains no dataset text. Rebuild with `python -m src.data` |
