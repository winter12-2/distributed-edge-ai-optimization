"""Cross-dataset figures using the notebook and HAR plotting conventions."""
import matplotlib.pyplot as plt
import numpy as np

from .figures import finish_figure

# Same palette, markers and line styles as uci_har/har_plots.py.
NAVY, NOTEBOOK_BLUE, LIGHT_BLUE = "#123b66", "#1f77b4", "#72afd4"
ARMS = {
    "natural": ("Natural FP32", NAVY, "o", "-"),
    "iid": ("IID FP32", NOTEBOOK_BLUE, "s", "--"),
    "int8": ("Natural INT8", LIGHT_BLUE, "^", "-."),
}


def finish(fig, path):
    finish_figure(fig, path, dpi=200, facecolor="white")


def comparison_axes(directory, filename, title, note, labels, panels):
    """Keep the numerical axes visible for signed changes on different scales."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.8 + .45 * len(labels)),
                             sharey=True, layout="constrained")
    fig.suptitle(title)
    y = np.arange(len(labels))
    for ax, (xlabel, values, fmt) in zip(axes, panels, strict=True):
        bars = ax.barh(y, values, color=NOTEBOOK_BLUE, height=.62)
        ax.bar_label(bars, fmt=fmt, padding=4, fontsize=9)
        ax.set(yticks=y, yticklabels=labels, xlabel=xlabel)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.22)
        lo, hi = min(0, min(values)), max(0, max(values))
        margin = (hi - lo or 1) * .22
        ax.set_xlim(lo - margin if lo < 0 else 0, hi + margin)
        if lo < 0:
            ax.axvline(0, color="black", linewidth=.8)
    axes[0].invert_yaxis()
    fig.supxlabel(note, fontsize=9)
    finish(fig, directory / filename)


def cross_dataset(directory, changes):
    c = changes[changes.category.isin(["classifier", "recovery", "pruning"])].copy()
    names = c.dataset.replace({"UCI HAR": "UCI HAR C"})
    names.loc[c.protocol == "rung_a"] = "UCI HAR A"
    labels = names + " · " + c.category.map({
        "classifier": "Classifier INT8", "pruning": "30% pruning", "recovery": "20-epoch recovery"})
    comparison_axes(directory, "compression.png", "Compression results across datasets",
                    "Test accuracy for MNIST and CIFAR-10 · Macro-F1 for UCI HAR · Three seeds except CIFAR-10 recovery (seed 42)",
                    labels, [("File size reduction (%)", c.serialized_bytes_saving_pct, "%.2f"),
                             ("Test score change (percentage points)", c.delta_pp, "%+.3f")])

    c = changes[((changes.category == "profile") & (changes.method == "dynamic_int8"))
                | ((changes.category == "classifier") & (changes.dataset == "UCI HAR"))]
    labels = [("UCI HAR A" if r.protocol == "rung_a" else "UCI HAR C")
              if r.dataset == "UCI HAR" else r.dataset for r in c.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    fig.suptitle("Classifier INT8 compared with FP32")
    for ax, values, title, unit in [
        (axes[0], c.serialized_bytes_saving_pct, "File size reduction", "Reduction (%)"),
        (axes[1], c.rss_change_mib, "Change in peak process RAM", "INT8 − FP32 (MiB)"),
    ]:
        bars = ax.bar(labels, values, color=NOTEBOOK_BLUE)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=title, ylabel=unit, ylim=(0, max(values) * 1.15))
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right", rotation_mode="anchor")
    fig.supxlabel("Individual image checkpoint profiles and three-seed UCI HAR means", fontsize=9)
    finish(fig, directory / "memory.png")

    c = changes[changes.category == "communication"]
    labels = c.dataset.map({"MNIST": "MNIST · both directions", "CIFAR-10": "CIFAR-10 · uploads",
                            "UCI HAR": "UCI HAR · uploads"})
    comparison_axes(directory, "communication.png", "Federated INT8 communication compared with FP32",
                    "Image accuracy after 10 rounds · HAR macro-F1 after 30 rounds · CIFAR-10 completion varies by method",
                    labels, [("Simulated two-way payload reduction (%)", c.total_mib_saving_pct, "%.2f"),
                             ("Test score change (percentage points)", c.delta_pp, "%+.3f")])


def har_figures(directory, summary, history, people, clients):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for i, (key, (label, color, marker, line)) in enumerate(ARMS.items()):
        series = history[history.method == key].groupby("round").val_macro_f1
        mean = series.mean() * 100
        ax.fill_between(mean.index, series.min() * 100, series.max() * 100, color=color, alpha=.12)
        ax.plot(mean.index, mean, color=color, label=label, marker=marker, markevery=(i, 4),
                markersize=5, linestyle=line)
    ax.set(xlabel="Federated round", ylabel="Validation macro-F1 (%)",
           title="UCI HAR federated convergence · mean and range over three seeds",
           xticks=[1, 5, 10, 15, 20, 25, 30])
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="lower right")
    finish(fig, directory / "11_har_federated_curves.png")

    data = summary[summary.protocol == "federated"].set_index("method").loc[list(ARMS)]
    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    x = np.arange(len(data))
    uploads = ax.bar(x, data.upload_mib, width=.55, color=NAVY, label="Upload")
    downloads = ax.bar(x, data.download_mib, bottom=data.upload_mib, width=.55,
                       color=LIGHT_BLUE, label="Download")
    ax.bar_label(uploads, label_type="center", fmt="%.2f", color="white")
    ax.bar_label(downloads, label_type="center", fmt="%.2f")
    ax.bar_label(downloads, fmt="%.2f", padding=3)
    ax.set(xticks=x, xticklabels=[arm[0] for arm in ARMS.values()],
           ylabel="Simulated payload (MiB)", ylim=(0, data.total_mib.max() * 1.13),
           title="UCI HAR federated communication · 17 clients over 30 rounds")
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    finish(fig, directory / "12_har_traffic.png")

    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    data = people.groupby(["participant", "method"]).macro_f1_pct.mean().unstack()
    x = np.arange(len(data))
    for i, (key, (label, color, _, _)) in enumerate(ARMS.items()):
        ax.bar(x + (i - 1) * .25, data[key], width=.25, label=label, color=color)
    ax.set(xticks=x, xticklabels=data.index, xlabel="Test participant ID",
           ylabel="Test macro-F1 (%)", ylim=(0, 105),
           title="UCI HAR federated results by participant · mean over three seeds")
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    finish(fig, directory / "13_har_participants.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 6.5), layout="constrained")
    fig.suptitle("UCI HAR training windows by client and activity · seed 42")
    labels = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]
    keys = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
    sub = clients[(clients.seed == 42) & clients.method.isin(["natural", "iid"])]
    vmax = sub[keys].to_numpy().max()
    for ax, key, title in zip(axes, ("natural", "iid"), ("Natural partition", "IID partition")):
        panel = sub[sub.method == key]
        values = panel[keys].to_numpy()
        chart = ax.imshow(values, vmin=0, vmax=vmax, cmap="Blues", aspect="auto")
        ax.set_yticks(range(len(panel)), panel.participants if key == "natural" else panel.client)
        ax.set_xticks(range(6), labels, rotation=35, ha="right")
        ax.set(title=title, ylabel="Participant ID" if key == "natural" else "Client index")
        for (i, j), val in np.ndenumerate(values):
            ax.text(j, i, str(val), ha="center", va="center", fontsize=8,
                    color="white" if val > vmax * .55 else NAVY)
    fig.colorbar(chart, ax=axes, shrink=.85, label="Windows")
    finish(fig, directory / "A12_har_client_counts.png")


def render(directory, summary, changes, history, people, clients):
    cross_dataset(directory, changes)
    har_figures(directory, summary, history, people, clients)

