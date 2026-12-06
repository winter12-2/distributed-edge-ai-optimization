"""Compare full-data CIFAR-10 federated training with a centralised reference."""

import argparse
from pathlib import Path

from benchmark_baseline import FOLLOWUP_RESULTS, ROOT, baseline, run_script


def federated_pilot(seed, rounds, output, figures):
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
    comparison = pd.read_csv(output / "client_selection_summary.csv")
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
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / "accuracy_by_round.png", dpi=150)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--figures-dir", type=Path, help="Directory for the accuracy-by-round figure.")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be positive.")
    output = args.output_dir or FOLLOWUP_RESULTS / f"federated_s{args.seed}_r{args.rounds}"
    figures = args.figures_dir or ROOT / "figures" / "followup" / output.resolve().name
    federated_pilot(args.seed, args.rounds, output.resolve(), figures.resolve())


if __name__ == "__main__":
    main()
