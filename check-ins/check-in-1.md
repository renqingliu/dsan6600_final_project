# Check-in 1: Problem, data, and evaluation plan

**Notebook:** [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb) (rendered with outputs)
**Figures:** [`figures/`](../figures)
**Progress video:** _link to be added_

---

## 1. Problem framing and scope

**Task.** Three-class sentiment classification of single sentences from financial news.
Given one sentence, predict whether the news is **positive**, **negative**, or
**neutral** *from an investor's point of view*, that is, whether it would be expected to
push the company's share price up, down, or not at all.

In the course's terms this is **multi-class classification**: one sentence in, a
probability for each of 3 classes out.

**Why this problem.** My undergraduate background is in accounting, and financial
sentiment is a case where general-purpose sentiment tools break. *"Operating loss
narrowed to EUR 0.4 m"* contains the words *loss* and *narrowed* and is good news. A
general sentiment model has no reason to know that a shrinking loss is positive, and
that kind of domain knowledge is exactly what a model has to learn from labelled data.

**Success criteria.**

| | Target |
|---|---|
| Must beat | the majority-class rule (test macro-F1 0.249) by a wide margin |
| Must beat | a TF-IDF + logistic regression baseline, for a neural model to be worth its cost |
| Stretch | macro-F1 at or above 0.85 with a fine-tuned pretrained Transformer |
| Understanding | explain *which* sentences each model gets wrong, not just its score |

**Scope.** This is a solo project, so it is deliberately narrow: one dataset, one task,
and three model families compared on one fixed test set. Explicitly out of scope:
document-level sentiment, aspect-based sentiment (which company is the sentiment
about), and predicting actual stock returns.

## 2. Dataset

| | |
|---|---|
| Name | Financial PhraseBank v1.0 (Malo et al., 2014) |
| Content | English sentences from financial news about listed (mostly Finnish) companies |
| Labels | negative / neutral / positive, each sentence labelled by 5 to 8 annotators with finance or business training |
| Version used | `Sentences_50Agree` (sentences where at least 50% of annotators agreed): 4,846 sentences |
| After cleaning | 4,836 sentences (see section 3) |
| License | Creative Commons BY-NC-SA 3.0, free for non-commercial academic use with attribution |
| Official sources | Hugging Face `takala/financial_phrasebank`; Kaggle; the authors' ResearchGate page |

The dataset ships as four overlapping files by annotator agreement (50%, 66%, 75%,
100%). We train on the 50% file, which has the most data, and keep each sentence's
**strictest agreement tier** as an extra column. That lets us evaluate separately on
easy (unanimous) and hard (contested) sentences.

**Access.** The data is not committed to the repo (license). `python scripts/download_data.py`
downloads it into `data/raw/`, trying Hugging Face first and falling back to a public
GitHub mirror; the script checks the line count of every file. We confirmed the mirror
line-for-line against a second, independent copy. Details in
[`data/README.md`](../data/README.md).

**Citation.** P. Malo, A. Sinha, P. Korhonen, J. Wallenius, P. Takala. "Good debt or bad
debt: Detecting semantic orientations in economic texts." *Journal of the Association
for Information Science and Technology*, 65(4), 2014.

## 3. Data audit / EDA

Full analysis and figures are in the notebook. The findings that shape the project:

**Duplicates (fixed).** 8 sentences appear twice. 6 have the same label both times (we
keep one copy); 2 have *conflicting* labels (we drop both copies). Without this, a
sentence could land in both training and test, which is leakage. 4,846 → 4,836 rows.

**Class imbalance.** Neutral 59.4%, positive 28.1%, negative 12.5%.

![class balance](../figures/01_class_balance.png)

**Annotator agreement.** 47% of sentences were labelled unanimously; 13% only reached
50-65% agreement. The contested tiers have relatively more positive and fewer neutral
sentences (positive is 31-37% of the two lower tiers against 25-27% of the two upper
ones), so the hardest judgement call is *positive vs neutral*.

![agreement](../figures/01_agreement_by_label.png)

**Sentence length.** Median 20 tokens, 99th percentile 45, maximum 80. The classes have
very similar length distributions, so length carries almost no signal. A padding length
of 64 covers essentially every sentence.

**Vocabulary.** 8,972 distinct word tokens in training, 53% of them seen only once.
About 6.5% of validation and test tokens never appear in training, and roughly 60% of
validation and test sentences contain at least one such unseen word (mostly company
names, places, and figures).

**Artifacts, biases, and likely failure modes.**

1. **Mis-encoded characters.** 111 sentences contain garbled Finnish characters
   (`Sepp+ñl+ñ` for *Seppälä*). They affect names, not sentiment words, so the text is
   left unchanged.
2. **Direction-word traps.** 32 positive sentences contain a "down" word (*loss
   narrowed*, *costs decreased*) and 40 negative sentences contain an "up" word
   (*costs increased*). Few in number, but a direct test of whether a model reads
   context rather than counting words.
3. **Label noise in the contested tiers.** On sentences where annotators split 50/50,
   some "errors" will really be disagreements about the label, which caps achievable
   accuracy there.
4. **Domain and time bias.** Almost all sentences concern Finnish companies around
   2004-2010, often in press-release style. Results here say little about other
   markets, other eras, or social-media text.

## 4. Evaluation plan

**Metrics.**

| Metric | Role |
|---|---|
| **Macro-F1** | **primary.** Unweighted mean of the three per-class F1 scores, so the 12% negative class counts as much as the 59% neutral class |
| Accuracy | reported alongside, because it is easy to interpret, but never used alone |
| Per-class F1 and confusion matrix | to see *which* classes get confused |
| Macro-F1 per agreement tier | to separate genuine errors from label ambiguity |

Why not accuracy alone: always predicting *neutral* scores **59.5% test accuracy** but
only **0.249 macro-F1**, because it gets F1 = 0 on two of the three classes.

**Splits.** 70 / 15 / 15 train / validation / test (3,385 / 725 / 726 sentences),
stratified on **label × agreement tier**, so each split has the same class balance and
the same mix of easy and hard sentences. Random seed 6600. The split is saved once in
`data/splits.csv` (ids only, no text) and every model in every check-in uses it.

**Protocol.** Hyperparameters, early stopping, and model choices are made on validation
only. The test set is evaluated once per final model.

## 5. Initial direction

**Check-in 2 (neural baseline).**

* Non-neural reference: TF-IDF features + logistic regression.
* Neural baseline: a **bidirectional LSTM** over word embeddings trained from scratch,
  in PyTorch, with early stopping on validation macro-F1. A BiLSTM reads the words in
  order, so in principle it can tell *loss narrowed* from *sales narrowed*, which
  bag-of-words cannot.

**Check-in 3 (extension).** Fine-tune a **pretrained Transformer** (DistilBERT, and
possibly a finance-domain BERT) on the same split, plus an ablation (for example,
freezing the encoder and training only the classification head versus full
fine-tuning). One caution already noted: some public "FinBERT" checkpoints were
fine-tuned *on Financial PhraseBank itself*, so using one would leak our test set into
the model. Any finance-domain checkpoint we use must be a pretraining-only checkpoint.

**Early probe.** The only model run so far is the majority-class floor above
(val macro-F1 0.248, test 0.249).

## How to reproduce this check-in

```bash
pip install -r requirements.txt
python scripts/download_data.py      # data/raw/
python -m src.data                   # rebuilds data/splits.csv (already committed)
jupyter notebook notebooks/01_eda.ipynb
```
