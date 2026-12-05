"""Run the multi-seed compression comparison and full-data federated pilot."""

import argparse
from copy import deepcopy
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
    import torch
    from torch import nn
    from torch.nn.utils import prune
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import CIFAR10

    from cifar10 import baseline_cifar10 as cifar
    from cifar10.channel_pruning import compact_uniform
    from cifar10.tuned_experiment import load_tuned_model
    from mnist.baseline_mnist import CNN, mnist_dataset

    torch.manual_seed(seed)
    if dataset == "cifar10":
        training = CIFAR10(cifar.ROOT / "data", train=True, download=True,
                           transform=cifar.cifar10_transform(train=True))
        train_indices, _ = cifar.tuned_split_indices(len(training))
        training = Subset(training, train_indices)
        test = CIFAR10(cifar.ROOT / "data", train=False, download=True,
                       transform=cifar.cifar10_transform())
        model = load_tuned_model(checkpoint)
        compact, widths = compact_uniform(model, amount=0.30)
        masked_layers = []
    else:
        training = mnist_dataset(train=True)
        test = mnist_dataset(train=False)
        model = CNN(1, 10)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        compact = deepcopy(model)
        widths = None
        masked_layers = [layer for layer in compact.modules() if isinstance(layer, nn.Conv2d)]
        for layer in masked_layers:
            prune.ln_structured(layer, "weight", amount=0.30, n=1, dim=0)

    train_loader = DataLoader(training, batch_size=64, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    test_loader = DataLoader(test, batch_size=64)
    quantized = torch.ao.quantization.quantize_dynamic(deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)
    optimizer = torch.optim.Adam(compact.parameters(), lr=0.0005)
    criterion = nn.CrossEntropyLoss()
    compact.train()
    for epoch in range(2):
        for images, labels in train_loader:
            optimizer.zero_grad()
            criterion(compact(images), labels).backward()
            optimizer.step()
        print(f"{dataset} seed {seed}: pruning fine-tune epoch {epoch + 1}/2", flush=True)
    for layer in masked_layers:
        prune.remove(layer, "weight")

    quantized_path = checkpoint.with_name("quantized_model.pt")
    pruned_path = checkpoint.with_name("pruned_structured_p30.pt")
    torch.save(quantized.state_dict(), quantized_path)
    pruned_state = compact.state_dict()
    if widths is not None:
        pruned_state = {"widths": list(widths), "format": "fp32", "state_dict": pruned_state}
    torch.save(pruned_state, pruned_path)
    return {
        "seed": seed,
        "baseline": accuracy,
        "dynamic_int8": cifar.check_accuracy(test_loader, quantized, "cpu"),
        "structured_pruning_30pct": cifar.check_accuracy(test_loader, compact, "cpu"),
    }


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
        "cifar10/federated_update3.py", "--from-scratch", "--seed", seed, "--rounds", rounds,
        "--data-fraction", 1, "--lr", 0.03, "--output-dir", output, "--only",
        "u3_iid_ideal", "u3_noniid_hetero_fedavg", "u3_noniid_hetero_selection",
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
