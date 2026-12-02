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
| Check-in 2: neural baseline (TF-IDF, BiLSTM) | [check-in-2.md](check-ins/check-in-2.md) | [02_baselines.ipynb](notebooks/02_baselines.ipynb) |
| Check-in 3: fine-tuned Transformers + ablation | [check-in-3.md](check-ins/check-in-3.md) | [03_finetune.ipynb](notebooks/03_finetune.ipynb) (Colab GPU) |

## Live demo

Open [`notebooks/04_demo.ipynb`](notebooks/04_demo.ipynb) in Google Colab with a T4 GPU and run all cells (about 3 minutes). It trains the best configuration (DistilBERT, full fine-tune) and then classifies any sentence you type.

## Quick start

```bash
pip install -r requirements.txt
python scripts/download_data.py      # downloads the dataset into data/raw/
python -m src.data                   # rebuilds data/splits.csv (already committed)
jupyter notebook notebooks/01_eda.ipynb        # Check-in 1
jupyter notebook notebooks/02_baselines.ipynb  # Check-in 2 (about 10 min on CPU)
# Check-in 3 needs a GPU: open notebooks/03_finetune.ipynb in Google Colab (about 20 min on a T4)
```

## Repository layout

```
check-ins/      one write-up per check-in
data/           data notes and the fixed split (data/raw/ is downloaded, not committed)
figures/        figures used in the write-ups
notebooks/      rendered notebooks, one per stage
results/        saved test metrics and predictions, for comparing stages
scripts/        data download
src/            shared code: data loading/splitting, tokenizer, BiLSTM, evaluation, plotting
```

## Data

Financial PhraseBank v1.0 (Malo et al., 2014), CC BY-NC-SA 3.0. See
[data/README.md](data/README.md).
