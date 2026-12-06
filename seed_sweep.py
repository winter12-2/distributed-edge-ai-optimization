"""Compare baseline, INT8, and structured pruning accuracy across seeds."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from benchmark_baseline import FOLLOWUP_RESULTS, baseline, read_json, write_json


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--datasets", nargs="+", choices=["mnist", "cifar10"], default=["mnist", "cifar10"])
    parser.add_argument("--output-dir", type=Path, default=FOLLOWUP_RESULTS / "seeds")
    args = parser.parse_args(argv)
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide at least two distinct seeds.")
    seed_sweep(args.seeds, args.datasets, args.output_dir.resolve())


if __name__ == "__main__":
    main()
