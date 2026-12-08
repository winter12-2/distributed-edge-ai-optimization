"""Load result files and produce per-dataset comparison tables and figures."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cifar10.tuned_checkpoint import TUNED_CHECKPOINT, tuned_metrics_path

from . import dataset_figures as figures
from .federated import load_summary, summary_table


MODES = ("float32", "int8", "combined")


@dataclass
class DatasetReport:
    dataset: str
    baseline: dict | None
    quantized: dict | None
    pruning: list | None
    combined: dict | None
    federated: dict | None
    rounds: pd.DataFrame | None

    @property
    def baseline_label(self):
        return "Tuned CIFAR-10 CNN" if self.dataset == "cifar10" else "Baseline CNN"

    @property
    def convergence_label(self):
        return "Tuned starting checkpoint" if self.dataset == "cifar10" else "Centralised baseline"


def load_report(dataset, results_dir):
    results_dir = Path(results_dir).resolve()

    def load_json(name, *legacy_names, tuned=False):
        path = result_file(results_dir, name, *legacy_names)
        if not path.is_file():
            print(f"Skip missing results: {path}")
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if tuned and data:
            entries = data if isinstance(data, list) else [data]
            if any(entry.get("source_checkpoint") != TUNED_CHECKPOINT.name for entry in entries):
                print(f"Skip {path.name} because it does not use the tuned checkpoint.")
                return None
        return data

    tuned = dataset == "cifar10"
    if tuned:
        baseline = load_json(tuned_metrics_path(results_dir))
    else:
        baseline = load_json("baseline_metrics.json", "results_baseline.json")
    quantized = load_json("quantization_metrics.json", "results_quantized.json", tuned=tuned)
    pruning = load_json("pruning_summary.json", "results_pruning_summary.json", tuned=tuned)
    combined = load_json("pruning_int8_metrics.json", "results_combined.json", tuned=tuned)
    federated = load_json("federated/communication_metrics.json", "communication_metrics.json",
                          "federated_results.json", tuned=tuned)
    csv_path = result_file(results_dir, "federated/communication_by_round.csv",
                           "communication_by_round.csv", "federated_results.csv")
    rounds = pd.read_csv(csv_path) if csv_path.is_file() and (federated or not tuned) else None
    if tuned and rounds is not None and "initial_test_accuracy" in federated:
        round_zero = {"round": 0}
        for column in rounds.columns:
            if column.startswith("accuracy_"):
                round_zero[column] = federated["initial_test_accuracy"]
            elif column.startswith(("cumulative_cost_", "sparsity_")):
                round_zero[column] = 0
        rounds = pd.concat([pd.DataFrame([round_zero]), rounds], ignore_index=True)
    return DatasetReport(dataset, baseline, quantized, pruning, combined, federated, rounds)


def result_file(directory, name, *legacy_names):
    primary = directory / name
    for path in (primary, *(directory / legacy for legacy in legacy_names)):
        if path.is_file():
            return path
    return primary


def section_tables(report):
    baseline, quantized, pruning, combined, federated = (
        report.baseline, report.quantized, report.pruning, report.combined, report.federated,
    )
    tables = {}
    if baseline:
        tables["Baseline"] = pd.DataFrame([{
            "Model": report.baseline_label, "Train accuracy (%)": baseline["train_accuracy"],
            "Test accuracy (%)": baseline["test_accuracy"], "Size (MB)": baseline["model_size_mb"],
            "Parameters": baseline["parameters"], "Epochs": baseline["epochs"], "Batch size": baseline["batch_size"],
        }])
    if quantized and baseline:
        tables["Dynamic INT8 quantization"] = pd.DataFrame([{
            "Method": quantized["quantization_type"], "Test accuracy (%)": quantized["test_accuracy"],
            "Change vs baseline (pp)": round(quantized["test_accuracy"] - baseline["test_accuracy"], 2),
            "Size (MB)": quantized["model_size_mb"], "Test loss": quantized["test_loss"],
        }])
    if pruning and baseline:
        tables["Pruning summary"] = pd.DataFrame([{
            "Model": row["model_name"], "Type": row["pruning_type"], "Amount": f"{row['pruning_amount']:.0%}",
            "Sparsity (%)": row["sparsity_percent"], "Accuracy before fine-tuning (%)": row["test_accuracy_before_finetune"],
            "Accuracy after fine-tuning (%)": row["test_accuracy_after_finetune"],
            "Change vs baseline (pp)": round(row["test_accuracy_after_finetune"] - baseline["test_accuracy"], 2),
            "Size (MB)": row["model_size_mb"],
        } for row in pruning])
    if combined and baseline:
        stages = (
            ("Baseline (centralised)", baseline),
            ("Pruned only", combined["pruned_only"]),
            ("Pruned + Quantized", combined["combined"]),
        )
        tables["Combined model"] = pd.DataFrame([{
            "Stage": label, "Accuracy (%)": row["test_accuracy"], "Size (MB)": row["model_size_mb"],
            "ms/sample": row.get("ms_per_sample"),
        } for label, row in stages])
    if federated:
        tables["Federated communication"] = pd.DataFrame([{
            "Mode": mode, "Final accuracy (%)": result["final_accuracy"],
            "Cost/round (MB)": result["cost_per_round_mb"], "Total cost (MB)": result["total_cost_mb"],
            "Avg sparsity (%)": result.get("avg_sparsity_pct", 0),
            "Rounds to 95% (self)": result.get("rounds_to_95pct_self"),
            "Rounds to 95% (baseline)": result.get("rounds_to_95pct_baseline"),
        } for mode in MODES if (result := federated.get(mode))])
    return tables


def comparison_table(report):
    rows = []
    if report.baseline:
        baseline = report.baseline
        rows.append((report.baseline_label, baseline["test_accuracy"],
                     round(baseline["model_size_mb"], 4), 0.0, baseline["parameters"]))
    if report.quantized:
        quantized = report.quantized
        rows.append(("Quantized (int8)", quantized["test_accuracy"],
                     quantized["model_size_mb"], 0.0, quantized["parameters"]))
    for row in report.pruning or ():
        rows.append((row["model_name"], row["test_accuracy_after_finetune"],
                     row["model_size_mb"], row["sparsity_percent"], row["parameters"]))
    if report.combined:
        combined = report.combined
        rows.append(("Pruned + Quantized", combined["combined"]["test_accuracy"],
                     combined["combined"]["model_size_mb"], combined["sparsity_percent"], combined["parameters"]))
    if report.federated:
        for mode in MODES:
            if result := report.federated.get(mode):
                rows.append((f"Federated ({mode})", result["final_accuracy"], result["total_cost_mb"],
                             result.get("avg_sparsity_pct", 0), report.federated["parameters"]))
    return pd.DataFrame(rows, columns=["Experiment", "Accuracy (%)", "Size (MB)", "Sparsity (%)", "Parameters"])


def print_findings(report):
    baseline, quantized = report.baseline, report.quantized
    if baseline and quantized:
        drop = baseline["test_accuracy"] - quantized["test_accuracy"]
        size_reduction = 100 * (1 - quantized["model_size_mb"] / baseline["model_size_mb"])
        print(f"INT8 accuracy drop {drop:.2f} pp, size reduction {size_reduction:.1f}%")
    if baseline and report.pruning:
        ranked = sorted(report.pruning, key=lambda row: row["test_accuracy_after_finetune"])
        for label, entry in (("Best", ranked[-1]), ("Worst", ranked[0])):
            print(f"{label} pruning result {entry['model_name']} at {entry['test_accuracy_after_finetune']:.2f}%")
        print(f"Maximum pruning sparsity {max(row['sparsity_percent'] for row in ranked):.1f}%")
    if baseline and report.combined:
        combined = report.combined["combined"]
        drop = baseline["test_accuracy"] - combined["test_accuracy"]
        size_reduction = 100 * (1 - combined["model_size_mb"] / baseline["model_size_mb"])
        print(f"Combined accuracy drop {drop:.2f} pp, size reduction {size_reduction:.1f}%, "
              f"sparsity {report.combined['sparsity_percent']:.1f}%")
    if report.federated:
        reference = report.federated.get("float32", {}).get("total_cost_mb")
        if reference:
            for mode in MODES:
                if result := report.federated.get(mode):
                    saving = 100 * (1 - result["total_cost_mb"] / reference)
                    print(f"Federated {mode} accuracy {result['final_accuracy']:.2f}%, "
                          f"cost {result['total_cost_mb']:.4f} MiB, saving vs float32 {saving:.1f}%")


def pruning_benchmarks(results_dir, checkpoint=TUNED_CHECKPOINT):
    rows = []
    if not checkpoint.is_file():
        return pd.DataFrame(rows)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    for path in sorted(Path(results_dir).glob("pruning/*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("source_checkpoint_sha256") != checkpoint_hash:
            continue
        common = {
            "Run": path.parent.name, "Extra epochs": report["epochs"],
            "Dense control (%)": report.get("dense_control", {}).get("test_accuracy"),
        }
        for row in report["structured"]:
            winner = row["winner"]
            rows.append({
                **common, "Method": f"{row['target']:.0%} size target ({winner})",
                "Test accuracy (%)": row["test_accuracy"],
                "FP32 checkpoint (bytes)": row["variants"][winner]["artifact"]["bytes"],
                "INT8 checkpoint (bytes)": row["dynamic_int8"]["artifact"]["bytes"],
                "INT8 test accuracy (%)": row["dynamic_int8"]["test_accuracy"],
            })
        for row in report["unstructured"]:
            int8 = row.get("dynamic_int8") or {}
            rows.append({
                **common, "Method": f"{row['amount']:.0%} unstructured pruning",
                "Test accuracy (%)": row["test_accuracy"],
                "FP32 checkpoint (bytes)": row["dense_artifact"]["bytes"],
                "CSR checkpoint (bytes)": row["storage_only_sparse_artifact"]["bytes"],
                "INT8 checkpoint (bytes)": int8.get("artifact", {}).get("bytes"),
                "INT8 test accuracy (%)": int8.get("test_accuracy"),
            })
    return pd.DataFrame(rows)


def report_dataset(dataset, results_dir, output, *, include_federated_tables=True):
    report = load_report(dataset, results_dir)
    tables = section_tables(report)
    comparison = comparison_table(report)
    tables["Cross-experiment comparison"] = comparison
    if dataset == "cifar10":
        tables["Tuned pruning benchmarks"] = pruning_benchmarks(results_dir)
        if include_federated_tables:
            for update in (2, 3):
                summary = load_summary(results_dir, update)
                if summary is not None:
                    tables[f"Federated Update {update}"] = summary_table(summary)
    for title, table in tables.items():
        if not table.empty:
            print(f"\n{title}")
            if title == "Cross-experiment comparison":
                print("Size (MB) gives the total communication cost for federated rows.")
            print(table.to_string(index=False))
    print_findings(report)
    with plt.rc_context(figures.DATASET_STYLE):
        figures.plot_accuracy_vs_size(comparison.to_dict("records"), output)
        figures.plot_federated_convergence(report.rounds, report.baseline, output,
                                           baseline_label=report.convergence_label)
        figures.plot_federated_frontier(report.rounds, output)
        figures.plot_all_accuracy(comparison, report.baseline, output)
        figures.plot_federated_cost(report.federated, report.baseline, output)
