"""Plot saved compression, inference RAM, and federated follow-up results."""

import argparse
import json
from pathlib import Path, PureWindowsPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cifar10.plot_update2 import PLOT_STYLE, hbar


ROOT = Path(__file__).resolve().parent
DATASETS = {"mnist": "MNIST", "cifar10": "CIFAR-10"}
NOTEBOOK_BLUE = "#1f77b4"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(figure, directory, name):
    path = directory / name
    figure.savefig(path, dpi=200, facecolor="white")
    plt.close(figure)
    print(f"Saved {path}")


def plot_seeds(results, output):
    methods = ["baseline", "dynamic_int8", "structured_pruning_30pct"]
    labels = ["Baseline", "Classifier INT8", "Structured pruning 30%"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    figure.suptitle("Compression accuracy across random seeds")
    for axis, (dataset, label) in zip(axes, DATASETS.items(), strict=True):
        report = read_json(results / "seeds" / f"{dataset}_summary.json")
        summary = report["test_accuracy_percent"]
        means = [summary[method]["mean"] for method in methods]
        deviation = [summary[method]["sample_stddev"] for method in methods]
        bars = axis.bar(labels, means, yerr=deviation, color=NOTEBOOK_BLUE, capsize=4)
        axis.bar_label(bars, labels=[f"{avg:.2f} ± {sd:.2f}" for avg, sd in zip(means, deviation)],
                       padding=4)
        axis.set_title(f"{label} ({len(report['by_seed'])} seeds)")
        axis.set_ylabel("Test accuracy (%)")
        axis.set_ylim(0, 110)
        plt.setp(axis.get_xticklabels(), rotation=15, ha="right", rotation_mode="anchor")
    figure.supxlabel("Labels show mean ± sample standard deviation")
    save(figure, output, "compression_accuracy_by_seed.png")


MODEL_LABELS = {
    "baseline_model": "Baseline",
    "baseline_tuned_model": "Tuned baseline",
    "quantized_model": "Classifier INT8",
    "quantized_model_analysis": "INT8 (analysis export)",
    "combined_model": "Pruning + INT8",
    "combined_pruned_only": "Combined workflow\n(pruning only)",
    "pruned_structured_p30": "Structured prune 30%",
    "pruned_structured_p60": "Structured prune 60%",
    "pruned_unstructured_p30": "Unstructured prune 30%",
    "pruned_unstructured_p60": "Unstructured prune 60%",
}


def plot_ram(results, output):
    report = read_json(results / "inference_ram.json")
    table = pd.DataFrame(report["models"])
    table["model"] = table["checkpoint"].map(lambda path: PureWindowsPath(path).stem)
    table["label"] = table["model"].map(MODEL_LABELS).fillna(table["model"])
    order = {name: index for index, name in enumerate(MODEL_LABELS)}
    table = table.sort_values("model", key=lambda values: values.map(order))
    figure, axes = plt.subplots(2, 2, figsize=(14, 8), sharey="row", layout="constrained")
    figure.suptitle(
        f"CPU inference RAM · batch {report['batch_size']} · {report['iterations']} forwards per checkpoint",
    )
    metrics = [
        ("peak_rss_during_inference_mib", "Peak process RAM (MiB)"),
        ("peak_increase_mib", "Increase above pre-inference RAM (MiB)"),
    ]
    for column, (dataset, label) in enumerate(DATASETS.items()):
        models = table.loc[table["dataset"] == dataset]
        axes[0, column].set_title(label)
        for row, (field, ylabel) in enumerate(metrics):
            axis = axes[row, column]
            bars = axis.bar(models["label"], models[field], color=NOTEBOOK_BLUE)
            axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
            axis.set_ylim(0, table[field].max() * 1.12)
            plt.setp(axis.get_xticklabels(), rotation=28, ha="right", rotation_mode="anchor", fontsize=8)
            if column == 0:
                axis.set_ylabel(ylabel)
    save(figure, output, "inference_ram_comparison.png")


def plot_federated_outcomes(directory, output):
    settings = read_json(directory / "federated_update3_settings.json")["args"]
    cases = ["u3_iid_ideal", "u3_noniid_hetero_fedavg", "u3_noniid_hetero_selection"]
    data = pd.read_csv(directory / "centralised_comparison.csv").set_index("experiment").loc[cases]
    labels = ["IID FedAvg", "Non-IID FedAvg\nHeterogeneous clients",
              "Non-IID FedAvg\nHardware-aware selection"]
    metrics = [
        ("mean_completion_rate", 100, "Client completion rate (%)", "{:.1f}"),
        ("dropped_deadline", 1, "Deadline drops (total)", "{:.0f}"),
        ("total_comm_mb", 1, "Estimated communication (MiB)", "{:.1f}"),
    ]
    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, layout="constrained")
        figure.suptitle(f"Federated client outcomes on CIFAR-10 ({settings['rounds']} rounds)")
        for axis, (field, factor, title, fmt) in zip(axes, metrics, strict=True):
            hbar(axis, labels, (data[field] * factor).tolist(), title, fmt)
        axes[0].yaxis.set_inverted(True)
        save(figure, output, "federated_client_outcomes.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "followup")
    parser.add_argument("--federated-dir", type=Path, help="Override the federated pilot results directory.")
    parser.add_argument("--output-dir", type=Path, help="Directory for figures (defaults to --results-dir).")
    args = parser.parse_args()
    output_dir = args.output_dir or args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_seeds(args.results_dir, output_dir)
    plot_ram(args.results_dir, output_dir)
    plot_federated_outcomes(args.federated_dir or args.results_dir / "federated_s42_r30", output_dir)


if __name__ == "__main__":
    main()
