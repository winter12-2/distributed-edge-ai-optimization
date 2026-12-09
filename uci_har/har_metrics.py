# step 2 - one evaluator for every model (cnn, rf, int8 etc)
# all metrics use the class order from har_config
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import har_config as C

LABELS = np.arange(C.N_CLASSES)


# basic metrics
# done from the confusion matrix so its fast enough for 1000 bootstrap runs
def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int = C.N_CLASSES) -> np.ndarray:
    # rows = true, cols = predicted
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    return np.bincount(y_true * n + y_pred, minlength=n * n).reshape(n, n)


def per_class_f1(cm: np.ndarray, classes: np.ndarray | None = None) -> np.ndarray:
    # f1 for each class, 0 if the class never shows up (same as sklearn)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1 if classes is None else f1[classes]


def macro_f1(y_true, y_pred) -> float:
    # macro f1 over all 6 classes
    return float(per_class_f1(confusion(y_true, y_pred)).mean())


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def per_participant_macro_f1(y_true, y_pred, subject) -> dict:
    # macro f1 for each person, only over the classes they actually did
    # None if they only have 1 class
    y_true, y_pred, subject = map(np.asarray, (y_true, y_pred, subject))
    out = {}
    for s in sorted(set(subject.tolist())):
        m = subject == s
        present = np.unique(y_true[m])
        if len(present) < 2:
            out[int(s)] = None
            continue
        cm = confusion(y_true[m], y_pred[m])
        out[int(s)] = float(per_class_f1(cm, present).mean())
    return out


def evaluate(y_true, y_pred, subject) -> dict:
    # all the metrics in one dict so it can be saved as json
    cm = confusion(y_true, y_pred)
    f1s = per_class_f1(cm)
    pp = per_participant_macro_f1(y_true, y_pred, subject)
    defined = [v for v in pp.values() if v is not None]
    return {
        "n_windows": int(len(y_true)),
        "macro_f1": float(f1s.mean()),
        "accuracy": accuracy(y_true, y_pred),
        "per_class_f1": {name: float(v) for name, v in zip(C.CLASS_NAMES, f1s)},
        "confusion_matrix": cm.tolist(),
        "class_order": C.CLASS_NAMES,
        "per_participant_macro_f1": {str(k): v for k, v in pp.items()},
        "participant_macro_f1_median": float(np.median(defined)) if defined else None,
        "participant_macro_f1_min": float(np.min(defined)) if defined else None,
    }


# bootstrap over participants
def _resample_plan(subject, n_boot: int, seed: int):
    # same seed = same resamples, so two models get compared on the same draws
    subject = np.asarray(subject)
    ids = np.array(sorted(set(subject.tolist())))
    idx_by_id = {s: np.flatnonzero(subject == s) for s in ids}
    rng = np.random.default_rng(seed)
    draws = rng.choice(ids, size=(n_boot, len(ids)), replace=True)
    return [np.concatenate([idx_by_id[s] for s in row]) for row in draws]


def participant_bootstrap(y_true, y_pred, subject,
                          n_boot: int = C.N_BOOTSTRAP,
                          seed: int = C.BOOTSTRAP_SEED) -> dict:
    # 95% ci for macro f1, resampling people with replacement
    # this is test set uncertainty, not the same thing as the sd across seeds
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    stats = np.array([macro_f1(y_true[i], y_pred[i])
                      for i in _resample_plan(subject, n_boot, seed)])
    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "ci95_low": float(np.percentile(stats, 2.5)),
        "ci95_high": float(np.percentile(stats, 97.5)),
        "n_boot": n_boot,
        "bootstrap_seed": seed,
        "n_participants": int(len(set(np.asarray(subject).tolist()))),
    }


def paired_participant_bootstrap(y_true, y_pred_a, y_pred_b, subject,
                                 n_boot: int = C.N_BOOTSTRAP,
                                 seed: int = C.BOOTSTRAP_SEED) -> dict:
    # 95% ci for f1(a) - f1(b) on the same resamples (like int8 vs fp32)
    y_true = np.asarray(y_true)
    a, b = np.asarray(y_pred_a), np.asarray(y_pred_b)
    diffs = np.array([macro_f1(y_true[i], a[i]) - macro_f1(y_true[i], b[i])
                      for i in _resample_plan(subject, n_boot, seed)])
    return {
        "diff_macro_f1": macro_f1(y_true, a) - macro_f1(y_true, b),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
        "n_boot": n_boot,
        "bootstrap_seed": seed,
    }


# saving
def save_predictions(path, y_true, y_pred, subject, prob=None) -> None:
    # one row per window (person, true, pred, probs if given)
    # figures get made from these so we dont have to rerun anything
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["index", "subject", "y_true", "y_pred"]
    if prob is not None:
        prob = np.asarray(prob)
        header += [f"p_{c}" for c in C.CLASS_NAMES]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(len(y_true)):
            row = [i, int(subject[i]), int(y_true[i]), int(y_pred[i])]
            if prob is not None:
                row += [f"{p:.6f}" for p in prob[i]]
            w.writerow(row)


def load_predictions(path) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {k: np.array([int(r[k]) for r in rows]) for k in ("subject", "y_true", "y_pred")}
    pcols = [k for k in rows[0] if k.startswith("p_")] if rows else []
    if pcols:
        out["prob"] = np.array([[float(r[k]) for k in pcols] for r in rows])
    return out


def save_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")