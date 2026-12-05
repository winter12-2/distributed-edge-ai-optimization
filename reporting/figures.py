"""Figure utilities shared by reports and notebook walkthroughs."""

from pathlib import Path

import matplotlib.pyplot as plt


def finish_figure(fig, path=None, *, show=False, tight=False, **save_options):
    if tight:
        fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, **save_options)
    if show:
        plt.show()
    plt.close(fig)


def epoch_plot(values, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(values) + 1), values, marker="o")
    ax.set(xlabel="Epoch", ylabel=ylabel, title=title)
    ax.grid(True)
    finish_figure(fig, path, show=True)


def comparison_bars(labels, values, ylabel, title, path=None, *, xlabel=None, figsize=(7, 5), rotation=15):
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(labels, values)
    ax.set(ylabel=ylabel, title=title)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.tick_params(axis="x", labelrotation=rotation)
    finish_figure(fig, path, show=True, tight=path is not None)


def edge_communication_estimate(table, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    devices = table["Number of Edge Devices"]
    for column, label in (
        ("Original Model Communication Cost (KB)", "Original Model"),
        ("Quantized Model Communication Cost (KB)", "Quantized Model"),
    ):
        ax.plot(devices, table[column], marker="o", label=label)
    ax.set(xlabel="Number of Edge Devices", ylabel="Communication Cost (KB)",
           title="Federated Learning Style Communication Cost Estimate")
    ax.legend()
    ax.grid(True)
    finish_figure(fig, path, show=True)
