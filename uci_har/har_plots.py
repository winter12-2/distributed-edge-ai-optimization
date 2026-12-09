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
FAST_TRACK_LABELS = {"fp32": "Rung A FP32", "classifier_int8": "Classifier INT8", "rf": "Random forest"}
FAST_TRACK_COLORS = {"fp32": "#2967a6", "classifier_int8": "#16806b", "rf": "#ad5b24"}


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fast_track_figures(rows, detail, sweeps, communication, display_seed, directory):
    methods = list(FAST_TRACK_LABELS)
    seeds = sorted({row["seed"] for row in rows})
    by_method = {method: [row for row in rows if row["method"] == method] for method in methods}
    positions = np.arange(len(seeds))
    activity = np.arange(C.N_CLASSES)

    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    for i, method in enumerate(methods):
        values = [detail[method]["test"]["per_class_f1"][name] for name in C.CLASS_NAMES]
        ax.bar(activity + (i - 1) * .25, np.asarray(values) * 100, width=.25,
               label=FAST_TRACK_LABELS[method], color=FAST_TRACK_COLORS[method])
    ax.set(xticks=activity, xticklabels=SHORT, ylabel="F1 (%)", ylim=(0, 105),
           title=f"F1 by activity on the official test split · seed {display_seed}")
    fig.legend(loc="outside lower center", ncols=len(methods), frameon=False)
    _save(fig, directory / "test_per_activity_f1.png")

    fig, axes = plt.subplots(1, len(methods), figsize=(12, 4.2), layout="constrained", sharey=True)
    matrices = [np.asarray(detail[method]["test"]["confusion_matrix"]) for method in methods]
    max_count = max(cm.max() for cm in matrices)
    for ax, method, cm in zip(axes, methods, matrices):
        chart = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max_count)
        for true, predicted in np.ndindex(cm.shape):
            count = cm[true, predicted]
            ax.text(predicted, true, str(count), ha="center", va="center", fontsize=8,
                    color="white" if count > max_count * .55 else "#20252c")
        ax.set(title=FAST_TRACK_LABELS[method], xticks=activity, yticks=activity, yticklabels=SHORT,
               xlabel="Predicted activity")
        ax.set_xticks(activity, SHORT, rotation=45, ha="right")
    axes[0].set_ylabel("True activity")
    fig.colorbar(chart, ax=axes, shrink=.75, label="Windows")
    fig.suptitle(f"Official test confusion matrices · seed {display_seed}")
    _save(fig, directory / "test_confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for i, method in enumerate(methods):
        values = 100 * np.array([row["test_macro_f1"] for row in by_method[method]])
        offset = (i - 1) * .18
        color = FAST_TRACK_COLORS[method]
        ax.scatter(positions + offset, values, label=FAST_TRACK_LABELS[method], color=color)
        ax.errorbar(len(seeds) + offset, values.mean(), yerr=values.std(ddof=1),
                    fmt="o", capsize=4, color=color)
    ax.axvline(len(seeds) - .5, color="#aaaaaa", linewidth=1)
    ax.set(xticks=np.arange(len(seeds) + 1), xticklabels=[*map(str, seeds), "Mean ± SD"],
           ylabel="Official test macro-F1 (%)", xlabel="Training seed", title="Macro-F1 across seeds")
    ax.legend()
    ax.grid(axis="y", alpha=.22)
    _save(fig, directory / "test_macro_f1_by_seed.png")

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for method in methods:
        series = by_method[method]
        ax.scatter([row["serialized_bytes"] / 1024 for row in series],
                   [row["test_macro_f1"] * 100 for row in series],
                   label=FAST_TRACK_LABELS[method], color=FAST_TRACK_COLORS[method])
    ax.set(xscale="log", xlabel="Serialized inference artifact (KiB, log scale)",
           ylabel="Official test macro-F1 (%)", title="Model size and accuracy")
    ax.grid(axis="y", alpha=.22)
    ax.legend()
    _save(fig, directory / "size_vs_test_macro_f1.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    measurements = (
        ("latency_median_ms", "Median latency", "ms"),
        ("latency_p95_ms", "p95 latency", "ms"),
        ("peak_rss_during_inference_mib", "Peak process RAM", "MiB"),
    )
    for ax, (key, title, unit) in zip(axes, measurements):
        for i, method in enumerate(methods[:2]):
            ax.bar(positions + (i - .5) * .35, [row[key] for row in by_method[method]],
                   width=.35, label=FAST_TRACK_LABELS[method], color=FAST_TRACK_COLORS[method])
        ax.set(xticks=positions, xticklabels=seeds, xlabel="Training seed", ylabel=unit, title=title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Batch-one inference on the host CPU · one thread")
    _save(fig, directory / "host_latency_and_ram.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for seed in seeds:
        series = sorted((row for row in sweeps if row["seed"] == seed), key=lambda row: row["keep_ratio"])
        ax.plot([row["keep_ratio"] * 100 for row in series],
                [row["val_macro_f1"] * 100 for row in series], marker="o", label=f"Seed {seed}")
    ax.set(xticks=[50, 75, 100], xlabel="Second convolution channels kept (%)",
           ylabel="Validation macro-F1 (%)", title="Channel pruning without recovery")
    ax.grid(axis="y", alpha=.22)
    ax.legend()
    _save(fig, directory / "pruning_without_recovery.png")

    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    totals = [communication["fp32_bytes_per_round"], communication["int8_bytes_per_round"]]
    bars = ax.bar(["FP32 updates", "INT8 updates"], totals, color=[FAST_TRACK_COLORS[m] for m in methods[:2]])
    ax.bar_label(bars, labels=[f"{value:,}" for value in totals], padding=4)
    ax.set(ylabel="Upload bytes per round", ylim=(0, max(totals) * 1.16),
           title=f"Estimated upload payload · {communication['uploaders']} participants per round")
    _save(fig, directory / "estimated_federated_upload.png")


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
