"""BiLSTM sentence classifier trained from scratch: vocabulary, model, training loop."""
import copy
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset

from src.text import tokenize

PAD, UNK = 0, 1
MAX_LEN = 64  # from the EDA: the longest sentence has 80 tokens, the 99th percentile 45


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- vocabulary
class Vocab:
    """Word -> integer id. Built from the training set only (no leakage).

    Words seen fewer than `min_freq` times become <unk>, which also teaches the
    model what to do with words it has never seen.
    """

    def __init__(self, sentences, min_freq=2):
        counts = Counter(t for s in sentences for t in tokenize(s))
        self.itos = ["<pad>", "<unk>"] + sorted(w for w, c in counts.items() if c >= min_freq)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, sentence):
        ids = [self.stoi.get(t, UNK) for t in tokenize(sentence)][:MAX_LEN]
        return ids or [UNK]


class SentenceData(Dataset):
    def __init__(self, sentences, labels, vocab):
        self.x = [vocab.encode(s) for s in sentences]
        self.y = list(labels)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def collate(batch):
    """Pad a batch of different-length sentences to the longest one in the batch."""
    ids, labels = zip(*batch)
    lengths = torch.tensor([len(x) for x in ids])
    padded = torch.full((len(ids), int(lengths.max())), PAD, dtype=torch.long)
    for i, x in enumerate(ids):
        padded[i, :len(x)] = torch.tensor(x)
    return padded, lengths, torch.tensor(labels, dtype=torch.long)


# ---------------------------------------------------------------- model
class BiLSTMClassifier(nn.Module):
    """embedding -> bidirectional LSTM -> [last forward state ; last backward state] -> linear.

    The output is 3 logits; nn.CrossEntropyLoss applies the softmax itself.
    """

    def __init__(self, vocab_size, embed_dim=100, hidden=64, n_classes=3, dropout=0.4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, ids, lengths):
        x = self.drop(self.embed(ids))                       # (B, T, E)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)  # skip the padding
        _, (h, _) = self.lstm(packed)                        # h: (2, B, H)
        sent = torch.cat([h[0], h[1]], dim=1)                # (B, 2H)
        return self.out(self.drop(sent))                     # (B, 3) logits


# ---------------------------------------------------------------- training
@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, probs = [], []
    for ids, lengths, _ in loader:
        p = torch.softmax(model(ids, lengths), dim=1)
        probs.append(p)
        preds.append(p.argmax(1))
    return torch.cat(preds).numpy(), torch.cat(probs).numpy()


def train(train_df, val_df, seed=6600, epochs=40, patience=6, lr=1e-3,
          batch_size=32, weight_decay=1e-4, class_weighted=False, **model_kw):
    """Train with AdamW and early stopping on validation macro-F1.

    Returns the model with its best-validation weights restored, the vocabulary,
    and a per-epoch history (train loss, val loss, val macro-F1).
    """
    set_seed(seed)
    vocab = Vocab(train_df.sentence)
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(SentenceData(train_df.sentence, train_df.label_id, vocab),
                          batch_size=batch_size, shuffle=True, collate_fn=collate, generator=g)
    val_dl = DataLoader(SentenceData(val_df.sentence, val_df.label_id, vocab),
                        batch_size=256, collate_fn=collate)

    model = BiLSTMClassifier(len(vocab), **model_kw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    weight = None
    if class_weighted:  # rarer classes count more in the loss: n / (k * n_class)
        counts = np.bincount(train_df.label_id, minlength=3)
        weight = torch.tensor(len(train_df) / (3 * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weight)

    history, best, best_state, waited = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids, lengths, y in train_dl:
            optimizer.zero_grad()
            loss = criterion(model(ids, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(y)

        model.eval()
        with torch.no_grad():  # unweighted, so val loss is comparable across runs
            val_loss = sum(nn.functional.cross_entropy(model(i, l), y).item() * len(y)
                           for i, l, y in val_dl) / len(val_df)
        val_pred, _ = predict(model, val_dl)
        val_f1 = f1_score(val_df.label_id, val_pred, average="macro")
        history.append({"epoch": epoch, "train_loss": total / len(train_df),
                        "val_loss": val_loss, "val_macro_f1": val_f1})

        if val_f1 > best:
            best, best_state, waited = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break

    model.load_state_dict(best_state)
    return model, vocab, history


def loader_for(df, vocab):
    return DataLoader(SentenceData(df.sentence, df.label_id, vocab),
                      batch_size=256, collate_fn=collate)
