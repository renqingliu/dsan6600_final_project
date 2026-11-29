"""Load Financial PhraseBank, clean it, and build the fixed train/val/test split.

Every later stage (baselines, BiLSTM, Transformer fine-tuning) reads the split
from data/splits.csv, so all models are evaluated on exactly the same test set.

Usage:
    python -m src.data          # (re)build data/splits.csv and print a summary
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits.csv"

SEED = 6600
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

# Each file is a superset of the next: every sentence in AllAgree is also in
# 75Agree, 66Agree and 50Agree. A sentence's agreement tier is the strictest
# file that contains it.
TIERS = [  # (file, tier name), strictest first
    ("Sentences_AllAgree.txt", "100%"),
    ("Sentences_75Agree.txt", "75-99%"),
    ("Sentences_66Agree.txt", "66-74%"),
    ("Sentences_50Agree.txt", "50-65%"),
]
TIER_ORDER = [t for _, t in TIERS][::-1]  # weakest -> strongest, for plots


def _read(fname):
    """Parse one file into (sentence, label) rows. Format: `sentence@label`."""
    text = (RAW / fname).read_bytes().decode("latin-1")
    rows = []
    for line in text.splitlines():
        sentence, _, label = line.rpartition("@")
        rows.append((sentence.strip(), label.strip()))
    return rows


def load_raw():
    """All 4,846 rows of the 50%-agreement file, with an agreement tier."""
    rows = _read("Sentences_50Agree.txt")
    df = pd.DataFrame(rows, columns=["sentence", "label"])
    df.insert(0, "id", range(len(df)))  # line number in the original file

    tier = pd.Series("50-65%", index=df.index)
    keys = list(zip(df.sentence, df.label))
    for fname, name in reversed(TIERS[:-1]):  # weakest first, so strictest wins
        members = set(_read(fname))
        hit = [k in members for k in keys]
        tier[hit] = name
    df["agreement"] = pd.Categorical(tier, categories=TIER_ORDER, ordered=True)
    return df


def clean(df):
    """Remove duplicate sentences so no sentence can appear in two splits.

    Sentences repeated with the same label keep their first copy. Sentences
    repeated with *different* labels are dropped entirely, because we cannot
    tell which label is right.
    """
    labels_per_sentence = df.groupby("sentence")["label"].nunique()
    conflicting = labels_per_sentence[labels_per_sentence > 1].index
    out = df[~df.sentence.isin(conflicting)]
    out = out.drop_duplicates(subset="sentence", keep="first")
    return out.reset_index(drop=True)


def build_splits(df, val_frac=0.15, test_frac=0.15, seed=SEED):
    """Stratified 70/15/15 split on label x agreement tier.

    Stratifying on both keeps the class balance *and* the mix of easy
    (unanimous) and hard (ambiguous) sentences the same in every split.
    """
    strata = df.label + "|" + df.agreement.astype(str)
    train_ids, hold_ids = train_test_split(
        df.id, test_size=val_frac + test_frac, stratify=strata, random_state=seed)
    hold = df.set_index("id").loc[hold_ids]
    hold_strata = hold.label + "|" + hold.agreement.astype(str)
    val_ids, test_ids = train_test_split(
        hold.index, test_size=test_frac / (val_frac + test_frac),
        stratify=hold_strata, random_state=seed)
    split = pd.Series("train", index=df.id)
    split[list(val_ids)] = "val"
    split[list(test_ids)] = "test"
    return split.rename("split").reset_index()


def load_splits():
    """The cleaned dataset with a `split` column, read from data/splits.csv.

    Returns a DataFrame with columns id, sentence, label, label_id, agreement,
    split. The split file stores only ids, so it carries no dataset text.
    """
    df = clean(load_raw())
    split = pd.read_csv(SPLITS)
    df = df.merge(split, on="id", how="inner", validate="one_to_one")
    df["label_id"] = df.label.map(LABEL2ID)
    return df


if __name__ == "__main__":
    raw = load_raw()
    df = clean(raw)
    build_splits(df).to_csv(SPLITS, index=False)
    print(f"raw rows {len(raw)}  ->  after removing duplicates {len(df)}")
    full = load_splits()
    print(pd.crosstab(full.split, full.label, margins=True))
