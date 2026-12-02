# Check-in 3: Advanced extension — fine-tuning pretrained Transformers

**Notebook:** [`notebooks/03_finetune.ipynb`](../notebooks/03_finetune.ipynb) (rendered with outputs; run on a Colab T4 GPU)
**Code:** [`src/finetune.py`](../src/finetune.py)
**Saved results:** [`results/ci3_finetune.json`](../results/ci3_finetune.json), per-sentence test predictions in [`results/ci3_test_predictions.csv`](../results/ci3_test_predictions.csv)
**Progress video:** _link to be added_

---

## Summary

Check-in 2 concluded that the BiLSTM lost to TF-IDF because it had to learn word
meanings from 3,385 sentences. The extension tests the fix: start from Transformers
**pretrained** on large text corpora and **fine-tune** them on the same split.

| Model | Test accuracy | Test macro-F1 (mean ± std, 3 seeds) |
|---|---|---|
| Majority class | 0.595 | 0.249 |
| TF-IDF + logistic regression (CI2) | 0.771 | 0.721 |
| BiLSTM from scratch (CI2) | 0.750 | 0.700 ± 0.001 |
| **DistilBERT, full fine-tune** | **0.850** | **0.836 ± 0.005** |
| DistilBERT, encoder frozen (ablation) | 0.760 | 0.719 ± 0.024 |
| FinBERT, full fine-tune | 0.848 | 0.833 ± 0.005 |

Pretraining plus fine-tuning improves macro-F1 by **0.11–0.14** over the Check-in 2
baselines. The ablation shows the gain needs the encoder to adapt: frozen, it is no better
than TF-IDF. Finance-specific pretraining (FinBERT) does not beat general-English
DistilBERT here.

![model comparison](../figures/03_model_comparison.png)

## 1. The extension

**Stronger architecture + transfer learning.** Instead of learning embeddings from scratch,
we take an encoder pretrained on large unlabelled corpora and fine-tune it end to end
with a new 3-way classification head.

| | DistilBERT | FinBERT |
|---|---|---|
| Checkpoint | `distilbert-base-uncased` | `yiyanghkust/finbert-pretrain` |
| Pretrained on | general English (books, Wikipedia) | financial text: 10-K/10-Q reports, earnings-call transcripts, analyst reports |
| Parameters | 67.0 M (6 layers) | 109.8 M (12 layers, BERT-base) |
| Tokenizer | WordPiece subwords, so no word is ever `<unk>` | WordPiece with a finance vocabulary |

**Leakage check.** Some public "FinBERT" models were fine-tuned *on Financial
PhraseBank itself*, which would leak our test set into the model. We use the
pretraining-only checkpoint, which has never seen these sentiment labels.

**Training procedure** (`src/finetune.py`), deliberately the same loop as the BiLSTM so
the comparison is controlled:

| Setting | Full fine-tune | Frozen encoder |
|---|---|---|
| Trainable weights | all (67.0 M / 109.8 M) | classification head only (0.59 M, 0.89%) |
| Optimizer | AdamW, lr 2e-5, weight decay 0.01 | AdamW, lr 1e-3, weight decay 0.01 |
| Schedule | linear warmup over 10% of steps, then linear decay | same |
| Epochs / early stopping | up to 5, patience 2 on validation macro-F1 | up to 20, patience 4 |
| Loss, batch, clipping | class-weighted cross-entropy, batch 32, max 64 tokens, grad-norm clip 1.0 | same |
| Seeds | 6600, 1, 2 | same |
| Hardware | Colab T4 GPU: about 2 min per DistilBERT run, 3.6 min per FinBERT run | about 2 min |

The learning rates differ for a reason: full fine-tuning should only nudge weights that
are already good (2e-5 is the standard BERT rate), while a frozen encoder leaves only a
small, freshly initialized head to train, which tolerates the Adam default of 1e-3.

## 2. Comparison and ablation

**Same evaluation protocol as Check-in 2:** the fixed split from `data/splits.csv`, the
same `src/evaluate.py`, model selection on validation, test evaluated once per model.

**Validation** (used for selection): DistilBERT full 0.830 ± 0.006, frozen 0.729 ± 0.016,
FinBERT full 0.847 ± 0.005. FinBERT is the model selected on validation, and it is used
for the error analysis below.

**Test, per class:**

| | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|
| TF-IDF (CI2) | 0.638 | 0.839 | 0.685 |
| BiLSTM (CI2) | 0.647 | 0.819 | 0.635 |
| DistilBERT, full | 0.836 | 0.881 | 0.792 |
| DistilBERT, frozen | 0.688 | 0.835 | 0.633 |
| FinBERT, full | 0.828 | 0.878 | 0.794 |

**Ablation: frozen encoder vs full fine-tuning (what changed: only whether the
pretrained weights may update).** Freezing the encoder costs 0.118 macro-F1 and puts the
model back at the TF-IDF level. The training curves show why: with only 0.89% of the
weights trainable, training loss stays high (underfitting), and validation macro-F1 is
noisy and plateaus near 0.73. General-purpose pretrained features are a good start, but
the encoder has to adapt to what "positive" and "negative" mean for investors.

![training curves](../figures/03_training_curves.png)

**Controlled comparison: general vs finance-domain pretraining.** FinBERT led on
validation by 0.016 but trailed on test by 0.003: the validation lead did not carry
over. We read this as **no measurable benefit** from domain pretraining on this
dataset, at 1.6× the parameters and about twice the training time. One plausible reason:
Financial PhraseBank is news written in plain English, closer to DistilBERT's general
corpus than to the 10-K and analyst-report language FinBERT was pretrained on.

## 3. Updated analysis

### What got better, and why

* **Fewer errors overall:** 112 test errors for FinBERT vs 166 (TF-IDF) and 179 (BiLSTM).
* **The minority classes improved most:** negative F1 rose from about 0.64 to 0.83, and
  negative recall from 62% to 90%. Positive-vs-negative mix-ups fell from 26 to 9.
* **Every agreement tier improved:** from 0.88 to 0.95 on unanimous sentences and by
  0.12–0.18 on the contested tiers.
* **Context, not keywords.** 59 test sentences are fixed that both baselines got wrong;
  27 go the other way. On the 12 direction-word trap sentences, 9 are right (TF-IDF 7,
  BiLSTM 5). Example: *"Small investors have voiced fears that the shares will end up
  with risk investors"* is now negative; both baselines said neutral.

Why: the two failure causes from Check-in 2 are both addressed. Word meanings come from
pretraining instead of 3,385 sentences, and the subword tokenizer means about 60% of
test sentences no longer lose an unseen word to `<unk>`.

![confusion](../figures/03_confusion.png)

![by agreement](../figures/03_by_agreement.png)

### What did not get better

* **Neutral vs positive** is still the main error: 80 of 112 errors (71%). Most of the
  model's most confident mistakes are announcements in the 50–65% agreement tier
  (*"Aho is proud of the company's new product, Lordi-Cola"*, labelled neutral), where
  the label itself is debatable.
* **Business logic the text does not spell out.** *"Unit costs for flight operations fell
  by 6.4 percent"* is good news; every model, including both fine-tuned Transformers,
  calls it negative, and the fine-tuned one does so with full confidence.
* **The frozen encoder** is no better than TF-IDF, despite 67 M pretrained weights.

### Remaining limitations

1. **Label noise caps the score.** On the contested tiers even the best model stays near
   0.63–0.84 macro-F1; some of that is disagreement in the labels, not model error.
2. **Narrow domain and time period.** Nearly all sentences are about Finnish companies in
   roughly 2004–2010. We have not tested on other markets, recent news, or social media.
3. **Sentence level only.** The model does not know *which* company a sentiment refers to,
   or combine sentences into a document-level view.
4. **Small test set for fine comparisons.** With 726 test sentences, differences under
   about 0.01 macro-F1 (such as DistilBERT vs FinBERT) are not meaningful.
5. **Calibration.** The fine-tuned model is often fully confident when wrong; its
   probabilities should not be read as reliable confidence without calibration.
