"""Matplotlib figures for the UCI HAR experiments."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import har_config as C

NAVY = "#123b66"
NOTEBOOK_BLUE = "#1f77b4"
LIGHT_BLUE = "#72afd4"
BLUE_SERIES = (NAVY, NOTEBOOK_BLUE, LIGHT_BLUE)
BLUE_MARKERS = ("o", "s", "^")
BLUE_LINES = ("-", "--", "-.")
ACTIVITY_COLORS = (NAVY, "#a0c8e2", "#235586", "#c7e0ee", NOTEBOOK_BLUE, LIGHT_BLUE)
SPLIT_COLORS = dict(zip(("train", "val", "test"), BLUE_SERIES))
SHORT = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]
FAST_TRACK_LABELS = {"fp32": "Rung A FP32", "classifier_int8": "Classifier INT8", "rf": "Random forest"}
FAST_TRACK_COLORS = dict(zip(FAST_TRACK_LABELS, BLUE_SERIES))


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        if ax.get_label() != "<colorbar>" and not ax.images:
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.22)
    fig.savefig(path, dpi=200, facecolor="white")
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
                    color="white" if count > max_count * .55 else NAVY)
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
        marker = BLUE_MARKERS[i]
        ax.scatter(positions + offset, values, label=FAST_TRACK_LABELS[method], color=color, marker=marker)
        ax.errorbar(len(seeds) + offset, values.mean(), yerr=values.std(ddof=1),
                    fmt=marker, capsize=4, color=color)
    ax.axvline(len(seeds) - .5, color="#a0c8e2", linewidth=1)
    ax.set(xticks=np.arange(len(seeds) + 1), xticklabels=[*map(str, seeds), "Mean ± SD"],
           ylabel="Official test macro-F1 (%)", xlabel="Training seed", title="Macro-F1 across seeds")
    ax.legend()
    _save(fig, directory / "test_macro_f1_by_seed.png")

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for method, marker in zip(methods, BLUE_MARKERS):
        series = by_method[method]
        ax.scatter([row["serialized_bytes"] / 1024 for row in series],
                   [row["test_macro_f1"] * 100 for row in series],
                   label=FAST_TRACK_LABELS[method], color=FAST_TRACK_COLORS[method], marker=marker)
    ax.set(xscale="log", xlabel="Serialized inference artifact (KiB, log scale)",
           ylabel="Official test macro-F1 (%)", title="Model size and accuracy")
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
    for seed, color, marker, line in zip(seeds, BLUE_SERIES, BLUE_MARKERS, BLUE_LINES):
        series = sorted((row for row in sweeps if row["seed"] == seed), key=lambda row: row["keep_ratio"])
        ax.plot([row["keep_ratio"] * 100 for row in series],
                [row["val_macro_f1"] * 100 for row in series],
                color=color, marker=marker, linestyle=line, label=f"Seed {seed}")
    ax.set(xticks=[50, 75, 100], xlabel="Second convolution channels kept (%)",
           ylabel="Validation macro-F1 (%)", title="Channel pruning without recovery")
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
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    w = 0.27
    x = np.arange(C.N_CLASSES)
    for i, (name, y) in enumerate(groups.items()):
        counts = np.bincount(y, minlength=C.N_CLASSES)
        ax.bar(x + (i - 1) * w, counts, w, label=f"{name} ({len(y)} windows)",
               color=SPLIT_COLORS[name])
    ax.set_xticks(x, SHORT)
    ax.set_ylabel("Windows")
    ax.set_title(f"Windows per activity by split (seed {manifest['seed']})")
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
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

    fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for c in range(C.N_CLASSES):
        vals = np.array([r[1][c] for r in rows])
        ax.bar(x, vals, 0.8, bottom=bottom, color=ACTIVITY_COLORS[c],
               edgecolor="white", linewidth=.45, label=SHORT[c])
        bottom += vals
    ax.set_xticks(x, [str(r[0]) for r in rows], fontsize=8)
    for tick, r in zip(ax.get_xticklabels(), rows):
        split = split_of[r[0]]
        tick.set_color("#47769a" if split == "test" else SPLIT_COLORS[split])
        tick.set_fontweight("bold")
    ax.set_xlabel("Participant ID (navy = train, blue = validation, muted blue = test)")
    ax.set_ylabel("Windows")
    ax.set_title(f"Windows per participant and activity (seed {manifest['seed']})")
    ax.legend(ncol=6, frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    _save(fig, path)


def example_windows(raw: dict, path, seed: int = 0) -> None:
    # one raw (not normalized) window per activity from train
    # rows = activities, cols = body acc / gyro / total acc
    tr = raw["train"]
    rng = np.random.default_rng(seed)
    t = np.arange(C.WINDOW_LEN) / C.SAMPLE_RATE_HZ
    groups = [("Body acc (g)", slice(0, 3)), ("Body gyro (rad/s)", slice(3, 6)),
              ("Total acc (g)", slice(6, 9))]
    fig, axes = plt.subplots(C.N_CLASSES, 3, figsize=(12, 13), sharex=True, layout="constrained")
    for c in range(C.N_CLASSES):
        idx = rng.choice(np.flatnonzero(tr["y"] == c))
        for j, (title, sl) in enumerate(groups):
            ax = axes[c, j]
            for k, (axis_name, color, line) in enumerate(zip("xyz", BLUE_SERIES, BLUE_LINES)):
                ax.plot(t, tr["X"][idx, sl][k], lw=1, label=axis_name, color=color, linestyle=line)
            if c == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"{SHORT[c]}\n(subj {tr['subject'][idx]})")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle("One unnormalized window per activity (training pool)")
    _save(fig, path)


def ladder_figures(details, directory):
    """Show equal-weight averages across seeds on the same official windows."""
    labels = {"A": "Rung A", "B": "Rung B", "C": "Rung C", "RF": "Random forest"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    scores = []
    for ax, (method, label) in zip(axes.flat, labels.items()):
        runs = [seed[method] for seed in details.values()]
        scores.append(np.mean([[r["per_class_f1"][name] for name in C.CLASS_NAMES]
                               for r in runs], axis=0))
        matrix = np.mean([r["confusion_matrix"] for r in runs], axis=0)
        percent = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
        for (row, col), value in np.ndenumerate(percent):
            ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if value > 55 else NAVY)
        ax.set_xticks(range(C.N_CLASSES), SHORT, rotation=35, ha="right")
        ax.set_yticks(range(C.N_CLASSES), SHORT)
        ax.set(title=label, xlabel="Predicted", ylabel="Actual")
    fig.suptitle("Official test confusion matrices   |   Mean row percentages across seeds")
    _save(fig, directory / "confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    x = np.arange(C.N_CLASSES)
    for i, (label, values) in enumerate(zip(labels.values(), scores)):
        ax.bar(x + (i - 1.5) * .2, 100 * values, width=.2, label=label,
               color=(*BLUE_SERIES, "#c7e0ee")[i])
    ax.set(xticks=x, xticklabels=SHORT, ylabel="Mean F1 (%)", ylim=(0, 105),
           title="Official test F1 by activity across seeds")
    fig.legend(loc="outside lower center", ncols=4, frameon=False)
    _save(fig, directory / "per_activity_f1.png")


def compression_figures(summary, curves, ladder_path, directory):
    labels = {"base": "Rung C", "classifier_int8": "Classifier INT8",
              "dense_continuation": "Dense continuation", "one_shot": "One-shot pruning"}
    styles = {
        "base": ("#235586", "o"), "classifier_int8": (LIGHT_BLUE, "s"),
        "dense_continuation": (NAVY, "D"), "one_shot": (NOTEBOOK_BLUE, "^"),
        "A": ("#47769a", "v"), "B": ("#579ac4", "P"), "RF": ("#a0c8e2", "X"),
    }
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 4), layout="constrained")
    for ax, seed in zip(axes, C.SEEDS):
        for method, line in zip(("dense_continuation", "one_shot"), BLUE_LINES):
            color, marker = styles[method]
            series = [r for r in curves if r["method"] == method and r["seed"] == seed]
            ax.plot([r["epoch"] for r in series], [100 * r["val_macro_f1"] for r in series],
                    color=color, label=labels[method], marker=marker, linestyle=line, markevery=[0, 2, 10, 20],
                    markersize=4)
        ax.set(title=f"Seed {seed}", xlabel="Recovery epoch", xticks=[0, 2, 10, 20])
    axes[0].set_ylabel("Validation macro-F1 (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Matched recovery from Rung C")
    _save(fig, directory / "recovery.png")

    with ladder_path.open(newline="") as stream:
        references = [r for r in csv.DictReader(stream) if r["method"] != "C"]
    labels.update(A="Rung A", B="Rung B", RF="Random forest")
    for key, unit, scale, filename in (
            ("serialized_bytes", "Serialized inference size (KiB, log scale)", 1024, "size"),
            ("peak_rss_during_inference_mib", "Peak process RSS (MiB)", 1, "ram")):
        fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
        for row in summary + references:
            color, marker = styles[row["method"]]
            if not row[key]:
                continue
            ax.scatter(float(row[key]) / scale, 100 * float(row["test_macro_f1"]),
                       color=color, marker=marker, s=68, label=labels[row["method"]])
        if key == "serialized_bytes":
            ax.set_xscale("log")
        ax.set(xlabel=unit, ylabel="Mean test macro-F1 across three seeds (%)",
               title="UCI HAR macro-F1 and model size" if filename == "size" else "UCI HAR macro-F1 and peak RAM")
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5))
        _save(fig, directory / f"f1_vs_{filename}.png")


def training_curves(history: list[dict], path, title: str) -> None:
    # loss and val macro f1 per epoch
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    a1.plot(ep, [h["train_loss"] for h in history], "o-", label="train", color=NAVY)
    a1.plot(ep, [h["val_loss"] for h in history], "s--", label="validation", color=NOTEBOOK_BLUE)
    a1.set_xlabel("Epoch"); a1.set_ylabel("Cross-entropy loss"); a1.legend(frameon=False)
    a2.plot(ep, [100 * h["val_macro_f1"] for h in history], "s-", color=NOTEBOOK_BLUE)
    a2.set_xlabel("Epoch"); a2.set_ylabel("Validation macro-F1 (%)")
    for a in (a1, a2):
        a.set_xticks(ep if len(ep) <= 10 else [1, *ep[4::5]])
    fig.suptitle(title)
    _save(fig, path)


def federated_figures(results, lock, directory):
    styles = {
        "natural": ("Natural FP32", NAVY, "o", "-"),
        "iid": ("IID FP32", NOTEBOOK_BLUE, "s", "--"),
        "int8": ("Natural INT8", LIGHT_BLUE, "^", "-."),
    }
    # convergence, mean val macro f1 per round, band = min to max over seeds
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for offset, (exp, (label, color, marker, line)) in enumerate(styles.items()):
        hs = []
        for seed in lock["seeds"]:
            with (results / exp / f"seed{seed}" / "history.csv").open(encoding="utf-8") as stream:
                hs.append([float(row["val_macro_f1"]) for row in csv.DictReader(stream)])
        a = np.vstack(hs) * 100
        r = np.arange(1, a.shape[1] + 1)
        ax.plot(r, a.mean(0), color=color, lw=1.8, label=label, marker=marker,
                markersize=4, markevery=(offset, 4), linestyle=line)
        ax.fill_between(r, a.min(0), a.max(0), color=color, alpha=.12, lw=0)
    ax.set(xlabel="Federated round", ylabel="Validation macro-F1 (%)",
           title=f"UCI HAR federated convergence (mean and range across {len(lock['seeds'])} seeds)")
    ax.legend(loc="lower right")
    _save(fig, directory / "federated_convergence.png")

    # communication, upload / download / total in separate panels
    with open(results / "summary.csv", encoding="utf-8") as f:
        summ = list(csv.DictReader(f))
    names = [s["experiment"] for s in summ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, layout="constrained")
    for ax, col, title in zip(axes, ["upload_MiB", "download_MiB", "total_MiB"],
                              ["Upload (MiB)", "Download (MiB)", "Total (MiB)"]):
        vals = [float(s[col if col in s else col.replace("_MiB", "_MB")]) for s in summ]
        bars = ax.bar([styles[n][0] for n in names], vals,
                      color=[styles[n][1] for n in names], width=.65)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set(title=title, ylim=(0, max(vals) * 1.15))
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle(f"Simulated HAR payload over {lock['rounds']} rounds ({lock['clients']} clients)")
    _save(fig, directory / "federated_communication.png")
