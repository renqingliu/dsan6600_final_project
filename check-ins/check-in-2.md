# Check-in 2: Neural baseline

**Notebook:** [`notebooks/02_baselines.ipynb`](../notebooks/02_baselines.ipynb) (rendered with outputs)
**Code:** [`src/bilstm.py`](../src/bilstm.py) (model and training loop), [`src/evaluate.py`](../src/evaluate.py) (metrics shared by every model)
**Saved results:** [`results/ci2_baselines.json`](../results/ci2_baselines.json)
**Progress video:** _link to be added_

---

## Summary

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| Majority class (always *neutral*) | 0.595 | 0.249 |
| TF-IDF + logistic regression | **0.771** | **0.721** |
| BiLSTM from scratch (mean ± std, 3 seeds) | 0.750 ± 0.003 | 0.700 ± 0.001 |

Both models learned real signal, far above the majority rule. The neural baseline
**did not beat** the bag-of-words baseline: TF-IDF is ahead by 0.02 macro-F1, well
outside the BiLSTM's seed-to-seed spread. The rest of this write-up explains what the
BiLSTM is, how it was trained, where both models fail, and why that points to
pretrained Transformers for Check-in 3.

## 1. Neural baseline: bidirectional LSTM

**Architecture** (`src/bilstm.py`, about 504k parameters):

| Step | Detail |
|---|---|
| Tokenizer | lower-cased word tokens (`src/text.py`), truncated at 64 tokens (EDA: 99th percentile is 45) |
| Vocabulary | built from the **training split only**; words seen ≥ 2 times (4,180 words + `<pad>` + `<unk>`) |
| Embedding | 100-dim, learned from scratch, dropout 0.4 |
| Encoder | 1-layer bidirectional LSTM, 64 hidden units per direction; padding skipped with `pack_padded_sequence` |
| Sentence vector | final forward state ⊕ final backward state (128-dim), dropout 0.4 |
| Output | linear layer → 3 logits (no softmax in the model; `CrossEntropyLoss` applies it) |

**Training procedure.**

| Setting | Value |
|---|---|
| Data | the fixed split from Check-in 1: 3,385 train / 725 validation / 726 test |
| Loss | cross-entropy, class-weighted by `n / (3 · n_class)` so the 12% negative class is not ignored |
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-4 |
| Batch size | 32, shuffled each epoch |
| Epochs | up to 40, **early stopping** on validation macro-F1 (patience 6), best weights restored |
| Gradient clipping | global norm 1.0 |
| Seeds | 6600, 1, 2 (same configuration, to measure run-to-run variation) |
| Hardware / time | laptop CPU, about 2 minutes per run |

**Design check.** Class weighting changed validation macro-F1 only slightly (0.723
unweighted vs 0.726 weighted, seed 6600). We kept it to match the TF-IDF setting.

## 2. Supporting non-neural baseline

TF-IDF features (sublinear term frequency) + logistic regression, vocabulary fit on the
training split. A small grid on **validation** over n-grams (1 vs 1–2), class weighting
(none vs balanced) and `C` ∈ {1, 3, 10, 30} picked **unigrams, balanced, C = 3**
(validation macro-F1 0.752). Bigrams did not help.

## 3. Results

**Validation** (used for all choices): TF-IDF 0.752 macro-F1; BiLSTM 0.721 (mean of 3
seeds; 0.726 / 0.711 / 0.727).

**Test** (evaluated once):

| | accuracy | macro-F1 | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|---|
| Majority | 0.595 | 0.249 | 0.000 | 0.746 | 0.000 |
| TF-IDF + LR | 0.771 | 0.721 | 0.638 | 0.839 | 0.685 |
| BiLSTM (mean of 3 seeds) | 0.750 | 0.700 | 0.647 | 0.819 | 0.635 |

**Training curves.** Validation loss is lowest at epoch 8 and then rises, while
validation macro-F1 keeps improving until epoch 31. The model is overfitting in the
sense of becoming over-confident (cross-entropy punishes confident mistakes), even as
more of its predictions land on the right class. This is why early stopping watches the
metric we report, macro-F1, rather than validation loss.

![training curves](../figures/02_bilstm_curves.png)

**Confusion matrices.** For both models about **60% of all errors are neutral ↔
positive**; positive ↔ negative is about 15%. The two models make the same kinds of
mistakes, and the BiLSTM makes a few more (179 vs 166 errors out of 726).

![confusion matrices](../figures/02_confusion.png)

**By annotator agreement.** Both models score about 0.87 macro-F1 on unanimously
labelled sentences and roughly 0.45–0.66 on the contested tiers. TF-IDF is slightly
ahead on every tier.

![by agreement](../figures/02_by_agreement.png)

### Qualitative examples (test set)

**Successes**, both models correct:

| True label | Sentence |
|---|---|
| negative | *Operating profit totaled EUR 3.8 mn, down from EUR 4.5 mn in the corresponding period in 2005.* |
| neutral | *The solution will be installed in the USA to support the North American operations of the customer.* |
| positive | *Finnair PLC carried a record 8.8 million passengers in 2006, an increase of 3.5 percent on the previous year…* |
| positive | *For the first nine months of 2010, Talvivaara's net loss narrowed to EUR 8.3 million from EUR 21.9 million…* (a direction-word trap: *loss narrowed*) |

**BiLSTM right, TF-IDF wrong** (43 such sentences; the reverse happens 56 times):

| True | TF-IDF | Sentence |
|---|---|---|
| neutral | negative | *In the first quarter of 2008, Sacanfil's net sales totalled EUR 50.0 mn and its operating profit EUR 4.7 mn.* |
| neutral | positive | *Olvi's target is to strengthen its market share in soft drinks…* |

**Failures**, both models wrong:

| True | Both predicted | Sentence |
|---|---|---|
| positive | negative | *Unit costs for flight operations fell by 6.4 percent.* |
| negative | positive | *The company initially estimated that it would cut up to 30 jobs.* |
| neutral | positive | *The Italian shipping group Grimaldi has increased its stake in the Finnish company Finnlines to 35.4 pct…* |
| positive | neutral | *After the transaction, Alma Media raised its stake in Talentum to 30.65% of the shares…* |

The last two say essentially the same thing ("a company increased its stake") yet carry
**different labels**. Both are from low-agreement tiers.

## 4. Failure analysis

**What breaks.**

1. **Neutral vs positive.** The dominant error. Many of these sentences are announcements
   (agreements signed, strategies published, stakes increased) where whether it counts as
   good news is a judgement call, and the labels themselves are inconsistent (the stake
   example above).
2. **Direction words without their subject.** *"Unit costs fell"* is good news; both models
   say negative because *fell* usually is. On the 12 "trap" sentences in the test set
   TF-IDF gets 7 right and the BiLSTM only 5. The BiLSTM has the architecture to use word
   order, but not enough data to learn when order matters.
3. **Contested labels.** Scores drop from about 0.87 on unanimous sentences to about 0.5
   on the lowest tiers. Part of that gap is label noise that no model can close.

**Why the BiLSTM does not beat TF-IDF.**

* **Too little data to learn language from scratch.** It must learn a vector for every
  word and about half a million weights from 3,385 sentences, where most words appear
  once or twice. TF-IDF needs one weight per word per class.
* **Unseen words.** About 60% of test sentences contain a word that is `<unk>` to the
  BiLSTM, so a word like *slumped* carries no information unless it appeared in training.
* **Fast overfitting**, visible in the rising validation loss, even with dropout, weight
  decay, and early stopping.

**Next, for Check-in 3.** The bottleneck is knowledge of language, not model capacity.
We will fine-tune a **pretrained Transformer** (DistilBERT) on the same split and
evaluate on the same test set. It arrives knowing what most words mean, splits unseen
words into known subword pieces, and attends to every word in context. Ablation: freeze
the pretrained encoder and train only the classification head, versus fine-tuning the
whole model, to measure how much of the gain comes from adapting the pretrained weights
to this task.
