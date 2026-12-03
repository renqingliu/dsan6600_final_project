# Financial News Sentiment with Deep Learning

DSAN 6600 (Deep Learning), Fall 2026 · semester project · Renqing Liu (solo)

Given one sentence from financial news, predict whether it is **positive**, **negative**
or **neutral** for an investor. Trained and evaluated on Financial PhraseBank. I compare
a bag-of-words baseline, a BiLSTM trained from scratch, and fine-tuned pretrained
Transformers, all on the same fixed test set.

**Short version of the results:** the BiLSTM lost to TF-IDF (macro-F1 0.700 vs 0.721),
because it had to learn word meanings from only 3,385 sentences. Fine-tuning a pretrained
DistilBERT fixed that and reached **0.836**. Freezing its encoder dropped it back to 0.719,
and finance-specific pretraining (FinBERT, 0.833) did not help.

| Model | Test macro-F1 |
|---|---|
| Always neutral | 0.249 |
| TF-IDF + logistic regression | 0.721 |
| BiLSTM from scratch (3 seeds) | 0.700 ± 0.001 |
| **DistilBERT, full fine-tune (3 seeds)** | **0.836 ± 0.005** |
| DistilBERT, encoder frozen (3 seeds) | 0.719 ± 0.024 |
| FinBERT, full fine-tune (3 seeds) | 0.833 ± 0.005 |

## Where to read

- **[report.md](report.md)**: the full story in one document (problem, data, models,
  results, failure analysis, limitations).
- Check-in write-ups, one per stage:

| Stage | Write-up | Notebook (rendered with outputs) |
|---|---|---|
| 1. Problem, data, EDA, evaluation plan | [check-in-1.md](check-ins/check-in-1.md) | [01_eda.ipynb](notebooks/01_eda.ipynb) |
| 2. Baselines: TF-IDF and BiLSTM | [check-in-2.md](check-ins/check-in-2.md) | [02_baselines.ipynb](notebooks/02_baselines.ipynb) |
| 3. Fine-tuned Transformers + ablation | [check-in-3.md](check-ins/check-in-3.md) | [03_finetune.ipynb](notebooks/03_finetune.ipynb) |
| Demo | | [04_demo.ipynb](notebooks/04_demo.ipynb) |

## Demo

[`notebooks/04_demo.ipynb`](notebooks/04_demo.ipynb) trains the best configuration
(DistilBERT, full fine-tune) and then classifies any sentence you type, showing the
probability of each class. Open it in Google Colab, choose a T4 GPU runtime, and run all
cells; it takes about 3 minutes. Direct link:
[open in Colab](https://colab.research.google.com/github/renqingliu/dsan6600_final_project/blob/main/notebooks/04_demo.ipynb).

A short recording of the demo is in [`demo/demo.mov`](demo/demo.mov) (36 seconds).

## How to run

**Environment.** Python 3.10+. `pip install -r requirements.txt` installs everything
(PyTorch, scikit-learn, pandas, matplotlib, Jupyter, transformers). Check-ins 1 and 2 run
on a laptop CPU. Check-in 3 and the demo need a GPU; I used a free Google Colab T4.

**Data.** The dataset is not in the repo because of its license (CC BY-NC-SA 3.0).

```bash
python scripts/download_data.py      # downloads Financial PhraseBank into data/raw/
python -m src.data                   # optional: rebuilds data/splits.csv (already committed)
```

More about the data files and the fixed split in [data/README.md](data/README.md).

**Training and evaluation, by stage.**

| What | How | Hardware / time |
|---|---|---|
| EDA | `jupyter notebook notebooks/01_eda.ipynb` | CPU, under 1 min |
| TF-IDF + BiLSTM (3 seeds) | `jupyter notebook notebooks/02_baselines.ipynb` | CPU, about 10 min |
| DistilBERT / FinBERT fine-tuning + ablation (9 runs) | open `notebooks/03_finetune.ipynb` in Colab, run all | T4 GPU, about 20 min |
| Quick path: one fine-tuned model + live predictions | open `notebooks/04_demo.ipynb` in Colab, run all | T4 GPU, about 3 min |

The Colab notebooks clone this repo and download the data themselves. All test metrics
are also saved in [`results/`](results/) (JSON, plus per-sentence test predictions), so the
numbers above can be checked without retraining.

## Repository layout

```
README.md          this page
report.md          final report
check-ins/         one write-up per check-in
data/              data notes and the fixed train/val/test split (data/raw/ is downloaded)
figures/           all figures used in the write-ups
notebooks/         01 EDA, 02 baselines, 03 fine-tuning, 04 demo
results/           saved test metrics and predictions for every model
scripts/           data download
src/
  data.py          loading, de-duplication, stratified split
  text.py          word tokenizer (EDA, TF-IDF, BiLSTM)
  bilstm.py        BiLSTM model and training loop
  finetune.py      Transformer fine-tuning (Hugging Face)
  evaluate.py      metrics shared by all models
  plotting.py      figure style
```

## Data source

P. Malo, A. Sinha, P. Korhonen, J. Wallenius, P. Takala. "Good debt or bad debt:
Detecting semantic orientations in economic texts." *Journal of the Association for
Information Science and Technology*, 65(4), 2014. Licensed CC BY-NC-SA 3.0.

## AI Disclosure
I used claude code during the project maily in these ways:
1. Provided data sources after I decided on the topic.
2. Wrote parts of the scripts during the training process. I told Claude what the code was for and which 3. method to use, which made the code more robust and readable.
3. Refined the wording of my written work, including README.md, report.md, and checkin.md, so the English reads more naturally.
4. Helped design the slides and structure the presentation.