# Financial News Sentiment with Deep Learning

DSAN 6600 (Deep Learning), Fall 2026 · semester project · Ryan (solo)

Classify single sentences from financial news as **positive**, **negative**, or
**neutral** from an investor's point of view, using the Financial PhraseBank dataset.
The project compares a non-neural baseline, a BiLSTM trained from scratch, and a
fine-tuned pretrained Transformer on one fixed test set.

## Project status

| Stage | Write-up | Main notebook |
|---|---|---|
| Check-in 1: problem, data, EDA, evaluation plan | [check-in-1.md](check-ins/check-in-1.md) | [01_eda.ipynb](notebooks/01_eda.ipynb) |
| Check-in 2: neural baseline | _upcoming_ | |
| Check-in 3: advanced extension | _upcoming_ | |

## Quick start

```bash
pip install -r requirements.txt
python scripts/download_data.py      # downloads the dataset into data/raw/
python -m src.data                   # rebuilds data/splits.csv (already committed)
jupyter notebook notebooks/01_eda.ipynb
```

## Repository layout

```
check-ins/      one write-up per check-in
data/           data notes and the fixed split (data/raw/ is downloaded, not committed)
figures/        figures used in the write-ups
notebooks/      rendered notebooks, one per stage
scripts/        data download
src/            shared code: loading/splitting, tokenizer, plotting style
```

## Data

Financial PhraseBank v1.0 (Malo et al., 2014), CC BY-NC-SA 3.0. See
[data/README.md](data/README.md).
