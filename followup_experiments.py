"""Run the multi-seed compression comparison and full-data federated pilot."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "followup"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_script(script, *args):
    subprocess.run([sys.executable, "-u", str(ROOT / script), *map(str, args)], check=True)


def baseline(dataset, seed, directory, *, full_training_set=False):
    cifar = dataset == "cifar10"
    name = "baseline_tuned" if cifar else "baseline"
    if full_training_set:
        name += "_full"
    checkpoint = directory / "models" / f"{name}_model.pt"
    metrics_path = directory / "results" / f"results_{name}.json"
    expected = {"seed": seed, "epochs": 40 if cifar else 5}
    if cifar:
        expected["train_examples"] = 50000 if full_training_set else 45000

    saved_checkpoint = ROOT / dataset / "models" / checkpoint.name
    saved_metrics = ROOT / dataset / "results" / metrics_path.name
    if cifar and not full_training_set and not checkpoint.exists() and not metrics_path.exists():
        if saved_checkpoint.is_file() and saved_metrics.is_file():
            saved = read_json(saved_metrics)
            if all(saved.get(key) == value for key, value in expected.items()):
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(saved_checkpoint, checkpoint)
                write_json(metrics_path, saved)

    if not checkpoint.is_file() or not metrics_path.is_file():
        if cifar:
            flags = ["--tuned"]
            if full_training_set:
                flags.append("--full-training-set")
            script = "cifar10/baseline_cifar10.py"
        else:
            flags = []
            script = "mnist/baseline_mnist.py"
        run_script(script, *flags, "--seed", seed, "--output-dir", directory)
    metrics = read_json(metrics_path)
    if any(metrics.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Baseline settings do not match this run: {metrics_path}")
    return checkpoint, metrics


def compression_trial(dataset, seed, checkpoint, accuracy):
    from compression_benchmark import run_seed_trial

    if dataset == "cifar10":
        from cifar10.experiments.compression import BENCHMARK
    else:
        from mnist.experiments.compression import BENCHMARK
    return run_seed_trial(BENCHMARK, seed, checkpoint, accuracy)


def seed_sweep(seeds, datasets, output):
    summary = {}
    for dataset in datasets:
        trials = []
        for seed in seeds:
            directory = output / dataset / f"seed_{seed}"
            checkpoint, metrics = baseline(dataset, seed, directory)
            trial_path = directory / "results" / "compression_trial.json"
            models = [checkpoint.with_name(name) for name in ("quantized_model.pt", "pruned_structured_p30.pt")]
            if not trial_path.is_file() or not all(path.is_file() for path in models):
                write_json(trial_path, compression_trial(dataset, seed, checkpoint, metrics["test_accuracy"]))
            trials.append(read_json(trial_path))
        methods = {}
        for method in ("baseline", "dynamic_int8", "structured_pruning_30pct"):
            accuracies = [trial[method] for trial in trials]
            methods[method] = {"mean": mean(accuracies), "sample_stddev": stdev(accuracies)}
        summary[dataset] = {"by_seed": trials, "test_accuracy_percent": methods}
        write_json(output / f"{dataset}_summary.json", summary[dataset])
    print(json.dumps(summary, indent=2))


def federated_pilot(seed, rounds, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    _, reference = baseline("cifar10", seed, output / "centralised", full_training_set=True)
    run_script(
        "cifar10/run_federated.py", "client-selection", "--from-scratch", "--seed", seed, "--rounds", rounds,
        "--data-fraction", 1, "--lr", 0.03, "--output-dir", output, "--only",
        "iid_fedavg", "non_iid_heterogeneous_fedavg", "hardware_selection",
    )
    comparison = pd.read_csv(output / "federated_update3_summary.csv")
    reference_accuracy = reference["test_accuracy"]
    comparison["centralised_test_accuracy_percent"] = reference_accuracy
    comparison["final_gap_percentage_points"] = reference_accuracy - 100 * comparison["final_accuracy"]
    comparison.to_csv(output / "centralised_comparison.csv", index=False)

    figure, axes = plt.subplots(figsize=(9, 5), layout="constrained")
    labels = ["IID FedAvg", "Non-IID FedAvg, heterogeneous", "Non-IID FedAvg, hardware selection"]
    for row, label in zip(comparison.itertuples(), labels, strict=True):
        history = pd.read_csv(output / f"federated_{row.experiment}_rounds.csv")
        axes.plot([0, *history["round"]],
                  [100 * row.initial_test_accuracy, *(100 * history["test_accuracy"])], label=label)
    axes.axhline(reference_accuracy, linestyle="--", color="black", label="Centralised test accuracy")
    axes.set(xlabel="Federated round", ylabel="CIFAR-10 test accuracy (%)")
    axes.legend()
    figure.savefig(output / "accuracy_by_round.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    seeds = commands.add_parser("seeds", help="Repeat baseline, INT8, and structured pruning.")
    seeds.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    seeds.add_argument("--datasets", nargs="+", choices=["mnist", "cifar10"], default=["mnist", "cifar10"])
    seeds.add_argument("--output-dir", type=Path, default=OUTPUT / "seeds")
    federated = commands.add_parser("federated", help="Train a centralised reference and run the federated pilot.")
    federated.add_argument("--seed", type=int, default=42)
    federated.add_argument("--rounds", type=int, default=30)
    federated.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.command == "seeds":
        if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Provide at least two distinct seeds.")
        seed_sweep(args.seeds, args.datasets, args.output_dir.resolve())
    else:
        if args.rounds < 1:
            parser.error("--rounds must be positive.")
        output = args.output_dir or OUTPUT / f"federated_s{args.seed}_r{args.rounds}"
        federated_pilot(args.seed, args.rounds, output.resolve())


if __name__ == "__main__":
    main()
