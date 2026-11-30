"""Evaluation used by every model in the project, so all numbers are comparable."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data import LABELS, TIER_ORDER

RESULTS = Path(__file__).resolve().parents[1] / "results"


def scores(y_true, y_pred):
    """Accuracy, macro-F1 and per-class F1. Labels are integer ids 0..2."""
    per_class = f1_score(y_true, y_pred, average=None, labels=range(len(LABELS)))
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro")}
    out.update({f"f1_{name}": f for name, f in zip(LABELS, per_class)})
    return {k: round(float(v), 4) for k, v in out.items()}


def scores_by_tier(df, y_pred):
    """Macro-F1 on each annotator-agreement tier (df must have label_id, agreement)."""
    rows = {}
    for tier in TIER_ORDER[::-1]:  # strongest agreement first
        m = (df.agreement == tier).values
        rows[tier] = round(float(f1_score(df.label_id.values[m], np.asarray(y_pred)[m],
                                          average="macro")), 4)
    return rows


def confusion(y_true, y_pred):
    """Confusion matrix as a labelled DataFrame: rows = true class, columns = predicted."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(LABELS)))
    return pd.DataFrame(cm, index=[f"true {l}" for l in LABELS],
                        columns=[f"pred {l}" for l in LABELS])


def save_results(name, payload):
    """Write results/<name>.json so later check-ins can compare against it."""
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2))
