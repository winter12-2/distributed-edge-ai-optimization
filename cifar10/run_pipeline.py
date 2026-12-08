"""Run the CIFAR-10 experiments from the saved tuned baseline."""

import argparse
import os
import subprocess
import sys

if __package__:
    from .tuned_checkpoint import ROOT, TUNED_CHECKPOINT, tuned_metrics_path
else:
    from tuned_checkpoint import ROOT, TUNED_CHECKPOINT, tuned_metrics_path

EXPERIMENTS = [
    ["experiments/compression.py", "quantize"],
    ["experiments/compression.py", "prune"],
    ["experiments/compression.py", "prune_int8"],
    ["benchmark_pruning.py", "--epochs", "2", "--unstructured", "0.30", "0.60", "--run-tag", "tuned_suite"],
    ["federated_simulation.py"],
    ["run_federated.py", "partitions", "--preset", "all", "--data-fraction", "0.1", "--rounds", "10"],
    ["run_federated.py", "client-selection"],
    ["../report_results.py", "dataset", "cifar10", "--federated"],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--skip-baseline", action="store_true",
                          help="Reuse the previously trained tuned baseline (default).")
    baseline.add_argument("--train-baseline", action="store_true",
                          help="Retrain the tuned baseline before running the experiments.")
    args = parser.parse_args()
    if not args.train_baseline:
        for artifact in (TUNED_CHECKPOINT, tuned_metrics_path()):
            if not artifact.is_file():
                parser.error(f"Missing tuned baseline artifact: {artifact}. Use --train-baseline to create it.")
    commands = EXPERIMENTS
    if args.train_baseline:
        commands = [["baseline_cifar10.py", "--tuned", "--seed", "42"], *commands]
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    for script, *options in commands:
        print(f"\nRunning {' '.join([script, *options])}", flush=True)
        subprocess.run([sys.executable, "-u", str(ROOT / script), *options], cwd=ROOT,
                       env=environment, check=True)
    print("\nCIFAR-10 experiments completed.", flush=True)


if __name__ == "__main__":
    main()
