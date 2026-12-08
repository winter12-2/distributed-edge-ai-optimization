"""Reuse or train baseline checkpoints for the follow-up benchmarks."""

import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
FOLLOWUP_RESULTS = ROOT / "results" / "followup"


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
    current_metrics = directory / "results" / f"{name}_metrics.json"
    legacy_metrics = current_metrics.with_name(f"results_{name}.json")
    metrics_path = current_metrics if current_metrics.is_file() or not legacy_metrics.is_file() else legacy_metrics
    expected = {"seed": seed, "epochs": 40 if cifar else 5}
    if cifar:
        expected["train_examples"] = 50000 if full_training_set else 45000

    saved_checkpoint = ROOT / dataset / "models" / checkpoint.name
    if cifar and not full_training_set and not checkpoint.exists() and not metrics_path.exists():
        from cifar10.tuned_checkpoint import tuned_metrics_path

        saved_metrics = tuned_metrics_path(ROOT / dataset / "results")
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
        metrics_path = current_metrics
    metrics = read_json(metrics_path)
    if any(metrics.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Baseline settings do not match this run: {metrics_path}")
    return checkpoint, metrics
