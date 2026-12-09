# figures for step 1 (data) and step 3 (training curves)
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import har_config as C

SPLIT_COLORS = {"train": "#2a6fdb", "val": "#e08a1e", "test": "#5b5b5b"}
SHORT = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def class_counts_by_split(raw: dict, manifest: dict, path) -> None:
    # windows per activity in train/val/test for one seed
    tr = raw["train"]
    groups = {
        "train": tr["y"][np.isin(tr["subject"], manifest["train_participants"])],
        "val": tr["y"][np.isin(tr["subject"], manifest["val_participants"])],
        "test": raw["test"]["y"],
    }
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.27
    x = np.arange(C.N_CLASSES)
    for i, (name, y) in enumerate(groups.items()):
        counts = np.bincount(y, minlength=C.N_CLASSES)
        ax.bar(x + (i - 1) * w, counts, w, label=f"{name} ({len(y)} windows)",
               color=SPLIT_COLORS[name])
    ax.set_xticks(x, SHORT)
    ax.set_ylabel("Windows")
    ax.set_title(f"Windows per activity by split (seed {manifest['seed']})")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def windows_by_participant(raw: dict, manifest: dict, path) -> None:
    # stacked bars per person by activity, label color shows the split
    rows = []
    for pool in (raw["train"], raw["test"]):
        for s in sorted(set(pool["subject"].tolist())):
            y = pool["y"][pool["subject"] == s]
            rows.append((s, np.bincount(y, minlength=C.N_CLASSES)))
    rows.sort(key=lambda r: r[0])
    split_of = {}
    for k, name in (("train_participants", "train"), ("val_participants", "val"),
                    ("test_participants", "test")):
        for s in manifest[k]:
            split_of[s] = name

    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    cmap = plt.get_cmap("tab10")
    for c in range(C.N_CLASSES):
        vals = np.array([r[1][c] for r in rows])
        ax.bar(x, vals, 0.8, bottom=bottom, color=cmap(c), label=SHORT[c])
        bottom += vals
    ax.set_xticks(x, [str(r[0]) for r in rows], fontsize=8)
    for tick, r in zip(ax.get_xticklabels(), rows):
        tick.set_color(SPLIT_COLORS[split_of.get(r[0], "test")])
        tick.set_fontweight("bold")
    ax.set_xlabel("Participant ID (label colour: blue = train, orange = validation, grey = test)")
    ax.set_ylabel("Windows")
    ax.set_title(f"Windows per participant and activity (seed {manifest['seed']})")
    ax.legend(ncol=6, frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def example_windows(raw: dict, path, seed: int = 0) -> None:
    # one raw (not normalized) window per activity from train
    # rows = activities, cols = body acc / gyro / total acc
    tr = raw["train"]
    rng = np.random.default_rng(seed)
    t = np.arange(C.WINDOW_LEN) / C.SAMPLE_RATE_HZ
    groups = [("Body acc (g)", slice(0, 3)), ("Body gyro (rad/s)", slice(3, 6)),
              ("Total acc (g)", slice(6, 9))]
    fig, axes = plt.subplots(C.N_CLASSES, 3, figsize=(12, 13), sharex=True)
    for c in range(C.N_CLASSES):
        idx = rng.choice(np.flatnonzero(tr["y"] == c))
        for j, (title, sl) in enumerate(groups):
            ax = axes[c, j]
            for k, axis_name in enumerate("xyz"):
                ax.plot(t, tr["X"][idx, sl][k], lw=1, label=axis_name)
            if c == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"{SHORT[c]}\n(subj {tr['subject'][idx]})")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle("One unnormalized window per activity (training pool)", y=1.0)
    fig.tight_layout()
    _save(fig, path)


def training_curves(history: list[dict], path, title: str) -> None:
    # loss and val macro f1 per epoch
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(ep, [h["train_loss"] for h in history], "o-", label="train")
    a1.plot(ep, [h["val_loss"] for h in history], "o-", label="validation")
    a1.set_xlabel("Epoch"); a1.set_ylabel("Cross-entropy loss"); a1.legend(frameon=False)
    a2.plot(ep, [100 * h["val_macro_f1"] for h in history], "o-", color="#e08a1e")
    a2.set_xlabel("Epoch"); a2.set_ylabel("Validation macro-F1 (%)")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
        a.set_xticks(ep)
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, path)