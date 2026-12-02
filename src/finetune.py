"""Fine-tune a pretrained Transformer (Hugging Face) for 3-class sentiment.

The training loop is the same shape as the BiLSTM's (src/bilstm.py): AdamW,
class-weighted cross-entropy, gradient clipping, early stopping on validation
macro-F1 with the best weights restored. Two additions from the PyTorch &
Training lecture: a linear warmup-then-decay learning-rate schedule, and the
option to freeze the pretrained encoder (the ablation in Check-in 3).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BertForSequenceClassification, BertTokenizerFast,
                          get_linear_schedule_with_warmup)

from src.bilstm import set_seed

MAX_LEN = 64


def encode(tokenizer, sentences, labels):
    """Sentences -> (input_ids, attention_mask, label) tensors, padded to MAX_LEN.

    The tokenizer splits words into subword pieces, so no word is ever <unk>.
    attention_mask is 1 for real tokens and 0 for padding (the course's "mask").
    """
    enc = tokenizer(list(sentences), truncation=True, max_length=MAX_LEN,
                    padding="max_length", return_tensors="pt")
    return TensorDataset(enc["input_ids"], enc["attention_mask"],
                         torch.tensor(list(labels), dtype=torch.long))


def load_pretrained(model_name):
    """Tokenizer + classification model. Older checkpoints (such as FinBERT, 2020)
    ship only a vocab.txt and a config without `model_type`, which the Auto
    classes in recent transformers cannot resolve; those are BERT models, so
    fall back to the BERT classes explicitly."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except (ValueError, OSError):
        tokenizer = BertTokenizerFast.from_pretrained(model_name, do_lower_case=True)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    except (ValueError, OSError):
        model = BertForSequenceClassification.from_pretrained(model_name, num_labels=3)
    return tokenizer, model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for ids, mask, _ in loader:
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        probs.append(torch.softmax(logits, dim=1).cpu())
    probs = torch.cat(probs).numpy()
    return probs.argmax(1), probs


def train(model_name, train_df, val_df, seed=6600, freeze_encoder=False, epochs=5,
          lr=2e-5, batch_size=32, patience=2, weight_decay=0.01, warmup_frac=0.1,
          device=None):
    """Fine-tune `model_name`. With freeze_encoder=True only the classification
    head on top of the pretrained encoder is trained.

    Returns the model (best validation weights restored), its tokenizer, the
    per-epoch history, and the number of trainable parameters.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    tokenizer, model = load_pretrained(model_name)
    if freeze_encoder:
        for p in model.base_model.parameters():
            p.requires_grad = False
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)

    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(encode(tokenizer, train_df.sentence, train_df.label_id),
                          batch_size=batch_size, shuffle=True, generator=g)
    val_dl = DataLoader(encode(tokenizer, val_df.sentence, val_df.label_id), batch_size=128)

    counts = np.bincount(train_df.label_id, minlength=3)
    weight = torch.tensor(len(train_df) / (3 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_dl)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(warmup_frac * total_steps),
                                                total_steps)

    history, best, best_state, waited = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids, mask, y in train_dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(input_ids=ids, attention_mask=mask).logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()                     # step-based schedule: once per batch
            total += loss.item() * len(y)

        val_pred, val_prob = predict(model, val_dl, device)
        val_loss = float(nn.functional.cross_entropy(
            torch.log(torch.tensor(val_prob).clamp_min(1e-12)),
            torch.tensor(val_df.label_id.values), reduction="mean"))
        val_f1 = f1_score(val_df.label_id, val_pred, average="macro")
        history.append({"epoch": epoch, "train_loss": total / len(train_df),
                        "val_loss": val_loss, "val_macro_f1": val_f1})
        if val_f1 > best:
            best, waited = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break

    model.load_state_dict(best_state)
    return model, tokenizer, history, n_trainable


def loader_for(tokenizer, df):
    return DataLoader(encode(tokenizer, df.sentence, df.label_id), batch_size=128)
