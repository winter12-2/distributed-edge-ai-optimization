"""Report the CIFAR-10 federated comparisons from their saved results."""

import json
from pathlib import PureWindowsPath

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cifar10.tuned_checkpoint import TUNED_CHECKPOINT

from .figures import finish_figure


SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#1f1f1d", "#6b6a63", "#e1e0d9"

PLOT_STYLE = {
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False,
}


def hbar(ax, labels, values, title, fmt):
    y = np.arange(len(labels))
    ax.barh(y, values, color=SERIES[0], height=0.6, edgecolor="white", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    vmax = max(values) if len(values) else 1
    for yi, v in zip(y, values):
        ax.text(v + vmax * 0.01, yi, fmt.format(v), va="center", fontsize=8, color=INK)
    ax.set_xlim(0, vmax * 1.18)


def load_summary(results, update):
    stem = "partition" if update == 2 else "client_selection"
    locations = ((results / "federated", stem), (results, stem), (results, f"federated_update{update}"))
    for directory, name in locations:
        summary_path = directory / f"{name}_summary.csv"
        settings_path = directory / f"{name}_settings.json"
        if summary_path.is_file() and settings_path.is_file():
            break
    else:
        print(f"Skip missing CIFAR-10 Update {update} summary or settings in {results}")
        return None
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    checkpoint = settings.get("args", {}).get("checkpoint") or ""
    if PureWindowsPath(checkpoint).name != TUNED_CHECKPOINT.name:
        print(f"Skip {summary_path.name} because it does not use the tuned checkpoint.")
        return None
    return pd.read_csv(summary_path)


def summary_table(summary):
    initial = summary.get("initial_test_accuracy", pd.Series(index=summary.index, dtype=float))
    final = summary["final_accuracy"]
    return pd.DataFrame({
        "Experiment": summary["experiment"],
        "Round-zero accuracy (%)": 100 * initial,
        "Final accuracy (%)": 100 * final,
        "Change (pp)": 100 * (final - initial),
        "Mean client completion (%)": 100 * summary["mean_completion_rate"],
        "Estimated communication (MiB)": summary["total_comm_mb"],
    }).round(2)


def plot_federated(results, output, update, summary):
    # Use the dataset's federated directory by default and still accept a run directory directly.
    results = results / "federated" if (results / "federated").is_dir() else results
    prefix = "update3_" if update == 3 else ""
    tags = summary["experiment"].tolist()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, tag in enumerate(tags):
        f = results / f"federated_{tag}_rounds.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        color = SERIES[i % len(SERIES)]
        row = summary.loc[summary["experiment"] == tag].iloc[0]
        rounds = r["round"].tolist()
        accuracy = (r["test_accuracy"] * 100).tolist()
        if pd.notna(row.get("initial_test_accuracy")):
            rounds.insert(0, 0)
            accuracy.insert(0, row["initial_test_accuracy"] * 100)
        ax.plot(rounds, accuracy, color=color, lw=2, marker="o", ms=4, label=tag)
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Global test accuracy (%)")
    title = ("CIFAR-10 federated (improved CNN): FedAvg vs FedProx vs client selection" if update == 3
             else "FedAvg on CIFAR-10: IID vs non-IID, ideal vs heterogeneous clients")
    ax.set_title(title, loc="left")
    if ax.lines:
        ax.legend(loc="lower right", fontsize=8)
        finish_figure(fig, output / f"{prefix}federated_accuracy_per_round.png", dpi=200, tight=True)
    else:
        plt.close(fig)
        print(f"Skip round plots without logs for update {update}.")
    panels = [
        ("final_accuracy", "Final accuracy (%)", "{:.1f}", 100),
        ("mean_round_time_s", "Mean round time (simulated s)", "{:.1f}", 1),
        ("mean_completion_rate", "Client completion rate (%)", "{:.0f}", 100),
        ("total_comm_mb", "Total communication (MB)", "{:.1f}", 1),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True)
    for ax, (col, title, fmt, scale) in zip(axes, panels):
        hbar(ax, tags, (summary[col] * scale).tolist(), title, fmt)
    finish_figure(fig, output / f"{prefix}federated_summary_metrics.png", dpi=200, tight=True)

    # Label distribution heatmaps (Update 2 only)
    if update == 3:
        return
    for tag in tags:
        f = results / f"federated_{tag}_label_counts.csv"
        if not f.exists() or "hetero" in tag:
            continue
        counts = pd.read_csv(f).drop(columns=["client"]).values
        fig, ax = plt.subplots(figsize=(7, 4.5))
        im = ax.imshow(counts, cmap="Blues", aspect="auto")
        ax.set_xlabel("Class")
        ax.set_ylabel("Client")
        ax.set_xticks(range(10))
        ax.set_yticks(range(counts.shape[0]))
        ax.grid(False)
        ax.set_title(f"Images per class on each client: {tag}", loc="left")
        fig.colorbar(im, ax=ax, label="Images")
        finish_figure(fig, output / f"federated_label_distribution_{tag}.png", dpi=200, tight=True)


def report_federated(results, output, updates):
    with plt.rc_context(PLOT_STYLE):
        for update in updates:
            summary = load_summary(results, update)
            if summary is not None:
                print(f"\nCIFAR-10 Federated Update {update}")
                print(summary_table(summary).to_string(index=False))
                plot_federated(results, output, update, summary)
