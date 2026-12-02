# Final report: financial news sentiment, from bag-of-words to fine-tuned Transformers

DSAN 6600, Fall 2026 · Renqing Liu · solo project

The check-in write-ups have the details for each stage
([1](check-ins/check-in-1.md), [2](check-ins/check-in-2.md), [3](check-ins/check-in-3.md)).
This report puts the whole project in one place.

---

## 1. Problem and motivation

I wanted a task where the domain matters, and my undergrad was in accounting, so
financial text was the obvious choice. The task: take one sentence from financial news
and say whether it is positive, negative or neutral **for an investor**. In other words,
would this news push the stock up, down, or not at all.

General sentiment tools have a hard time with this. My favourite example from the data is
*"Operating loss narrowed to EUR 0.4 mn"*. It has the word *loss* in it, and it is good
news, because the loss got smaller. Same with costs: if costs go down that is good, if
sales go down that is bad, and the verb is the same in both cases. A model has to pick
this up from labelled examples.

The question I ended up studying is pretty simple: with only a few thousand labelled
sentences, what actually helps? Reading the words in order, or bringing in knowledge
from pretraining?

## 2. Data and evaluation

I used **Financial PhraseBank** (Malo et al., 2014), CC BY-NC-SA 3.0. It is around 4,800
English sentences from news about listed companies, mostly Finnish ones, each labelled by
5 to 8 annotators with finance background. The dataset comes in four files depending on
how many annotators agreed. I trained on the biggest one (at least 50% agreement) and
kept each sentence's agreement level as a column, which turned out to be really useful
later for the error analysis.

Some things I found in the EDA ([notebook 01](notebooks/01_eda.ipynb)):

- 8 sentences show up twice, and 2 of them have different labels each time. I kept one
  copy of the consistent ones and dropped the conflicting ones, so the same sentence can
  never be in both train and test. After this there are 4,836 sentences.
- The classes are imbalanced: 59% neutral, 28% positive, 12% negative.
- Almost half of the sentences were labelled unanimously. In the low-agreement groups
  there is relatively more positive and less neutral, so I guessed early that
  *positive vs neutral* would be the main source of errors. That guess held for every
  model.
- Sentences are short (median 20 tokens). Over half of the training vocabulary appears
  only once, and about 60% of test sentences contain at least one word that never
  appears in training.

![class balance](figures/01_class_balance.png)

**How I evaluated.** The split is 70/15/15 (3,385 / 725 / 726), stratified on label *and*
agreement tier, seed 6600, and saved once to `data/splits.csv`. Every model in the
project uses this exact split and the same scoring code (`src/evaluate.py`). I made all
choices on the validation set and ran each final model on the test set only once.

The main metric is **macro-F1**. Accuracy alone is misleading here: always predicting
*neutral* gives 59.5% test accuracy but only 0.249 macro-F1, since it scores zero on the
other two classes. I also report per-class F1, confusion matrices, and macro-F1 for each
agreement tier. Every neural model was trained with 3 seeds (6600, 1, 2) so I could tell
a real difference from a lucky run.

## 3. Models

**TF-IDF + logistic regression** (non-neural reference). Unigrams, class-balanced
weights, C = 3, picked on validation. It just looks at which words appear, with no word
order at all.

**BiLSTM from scratch** (Check-in 2 neural baseline, [`src/bilstm.py`](src/bilstm.py)).
Word tokens with a vocabulary built from the training split only (words seen at least
twice, everything else is `<unk>`), 100-dim embeddings learned from scratch, a 1-layer
bidirectional LSTM with 64 hidden units each way, and the final forward and backward
states concatenated into a linear layer. Trained with class-weighted cross-entropy,
AdamW (lr 1e-3, weight decay 1e-4), batch 32, dropout 0.4, gradient clipping at 1.0, and
early stopping on validation macro-F1. About 504k parameters.

**Fine-tuned Transformers** (Check-in 3 extension, [`src/finetune.py`](src/finetune.py)).
I kept the training loop the same as the BiLSTM on purpose, so the comparison is fair:
same loss, optimizer, clipping and early stopping. The only additions are a linear
warmup/decay schedule and the option to freeze the encoder. Three experiments:

| | Model | What is trained | lr |
|---|---|---|---|
| A | DistilBERT (`distilbert-base-uncased`, 67 M params) | everything | 2e-5 |
| B (ablation) | DistilBERT | only the classification head, encoder frozen (0.59 M params, 0.89%) | 1e-3 |
| C | FinBERT (`yiyanghkust/finbert-pretrain`, 110 M params) | everything | 2e-5 |

One thing I had to be careful about: some public "FinBERT" models were fine-tuned *on
Financial PhraseBank itself*, which would leak my test set into the model. The checkpoint
I used was only pretrained on financial text (10-K/10-Q reports, earnings-call
transcripts, analyst reports) and never saw these labels. Training ran on a free Colab T4
GPU, about 2 minutes per DistilBERT run and 3.6 minutes per FinBERT run.

## 4. Results

| Model | Test accuracy | Test macro-F1 | F1 neg | F1 neu | F1 pos |
|---|---|---|---|---|---|
| Always neutral | 0.595 | 0.249 | 0.000 | 0.746 | 0.000 |
| TF-IDF + LR | 0.771 | 0.721 | 0.638 | 0.839 | 0.685 |
| BiLSTM (3 seeds) | 0.750 | 0.700 ± 0.001 | 0.647 | 0.819 | 0.635 |
| **DistilBERT, full** (3 seeds) | **0.850** | **0.836 ± 0.005** | 0.836 | 0.881 | 0.792 |
| DistilBERT, frozen (3 seeds) | 0.760 | 0.719 ± 0.024 | 0.688 | 0.835 | 0.633 |
| FinBERT, full (3 seeds) | 0.848 | 0.833 ± 0.005 | 0.828 | 0.878 | 0.794 |

![model comparison](figures/03_model_comparison.png)

The first surprise came in Check-in 2: **the BiLSTM lost to TF-IDF**, 0.700 vs 0.721, and
the seed-to-seed spread was only 0.001, so this was not bad luck. When I looked into it,
83% of the BiLSTM's parameters are the word embeddings (4,182 × 100). It has to learn
what every word means from 3,385 sentences, where most words appear once or twice, and
60% of test sentences have a word it can only see as `<unk>`. Its training curve also
showed validation loss going up after epoch 8 while macro-F1 kept improving until epoch
31, so it was becoming over-confident. That's why I stopped on macro-F1, not on the loss.

So my conclusion after Check-in 2 was that the problem is not the architecture but the
lack of knowledge about language. Check-in 3 tested this directly. Fine-tuned DistilBERT
reached **0.836**, about 0.12 above TF-IDF and 0.14 above the BiLSTM, more than
twenty times the seed spread. The minority classes improved the most: F1 on negative
went from about 0.64 to 0.84.

The two controlled comparisons were the most interesting part for me:

- **Ablation, frozen encoder: 0.719.** If I only train the head and keep the pretrained
  encoder fixed, the score goes right back to the TF-IDF level. Its training loss stayed
  high, so it was underfitting. The pretrained features by themselves are not enough;
  the encoder has to adapt to what "positive" means for investors.
- **Finance pretraining: FinBERT 0.833 vs DistilBERT 0.836.** FinBERT was a bit better on
  validation (0.847 vs 0.830) but not on test, so the lead did not carry over. I can't
  see any benefit from domain pretraining here, and FinBERT is 1.6× bigger and about twice
  as slow to train. My guess is that PhraseBank is plain-English news, which is closer to
  DistilBERT's general corpus than to 10-Ks and analyst reports.

## 5. Failure analysis

The confusion matrices show where things changed. Errors went from 179 (BiLSTM) to 112
(FinBERT, the model selected on validation). Positive/negative mix-ups almost disappeared
(26 → 9), and recall on negative sentences went from 62% to 90%. The model also fixed 59
test sentences that *both* baselines got wrong, for example *"Small investors have voiced
fears that the shares will end up with risk investors"*, which is negative even though it
has the word *up* in it.

![confusion](figures/03_confusion.png)

What did not get fixed:

**Neutral vs positive** is still 80 of the 112 errors (71%). A lot of these are company
announcements where it's honestly a judgement call, and the labels are not always
consistent. I found *"Grimaldi has increased its stake in Finnlines"* labelled neutral and
*"Alma Media raised its stake in Talentum"* labelled positive. They basically say the same
thing. On sentences with only 50-65% annotator agreement, even the best model is around
0.63 macro-F1, compared to 0.95 on unanimous ones. Part of that gap is the labels, not
the model.

![by agreement](figures/03_by_agreement.png)

**Business logic that the text doesn't say.** *"Unit costs for flight operations fell by
6.4 percent"* is good news. Every model calls it negative, and the fine-tuned one does so
with 100% confidence. On the 12 "direction-word trap" sentences the fine-tuned model gets
9 right (TF-IDF 7, BiLSTM 5), but this one it never gets.

**Over-confidence.** The most confident wrong predictions of the fine-tuned model have
probability 1.00. I would not trust its probabilities as real confidence scores.

## 6. Limitations and future work

- The data is narrow: mostly Finnish companies, roughly 2004-2010, press-release style.
  I have not tested it on other markets, recent news or social media, so I don't know how
  well it generalizes.
- It works on single sentences. It does not know which company the sentiment is about,
  and it can't combine sentences into a view of a whole article.
- The test set has 726 sentences, so differences smaller than about 0.01 macro-F1 (like
  DistilBERT vs FinBERT) don't mean much.
- Label noise puts a ceiling on the contested sentences.

If I continued, I would first calibrate the probabilities (temperature scaling on the
validation set), since the model is so often confidently wrong. Then I'd like to test on
newer, non-Finnish financial news to see how much performance drops. And I'd try
parameter-efficient fine-tuning like LoRA. The frozen-encoder ablation shows that some
adaptation of the encoder is needed, so it would be interesting to see whether adapting
a small fraction of the weights gets close to full fine-tuning.

## 7. What I learned

The biggest lesson for me is that with a small dataset, a more complex model trained from
scratch can lose to a simple baseline, and pretraining is what changes that. But
pretrained features alone weren't enough either; the model had to adapt. I also learned
how much the evaluation setup matters: without the fixed split, the multiple seeds and the
per-tier scores, I could easily have believed FinBERT was better, or blamed the model for
errors that are really in the labels.

## Reproducing

Setup, data download and how to run every stage are in the [README](README.md).
