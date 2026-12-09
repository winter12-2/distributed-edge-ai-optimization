"""Sample CPU process RAM during inference in a fresh process per checkpoint."""

import argparse
from collections import OrderedDict
import gc
import json
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread


ROOT = Path(__file__).resolve().parent


def load_model(dataset, checkpoint):
    import torch
    from torch import nn

    if dataset == "uci_har":
        sys.path.insert(0, str(ROOT / "uci_har"))
        from har_edge import load_export

        return load_export(checkpoint)


    from cifar10.baseline_cifar10 import CIFAR10CNN, CNN as CIFAR10BaselineCNN
    from cifar10.channel_pruning import load_artifact
    from mnist.baseline_mnist import CNN as MNISTCNN

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if dataset == "cifar10" and "format" in state:
        return load_artifact(checkpoint)
    if dataset == "mnist":
        if "fc3.weight" in state or "fc3._packed_params._packed_params" in state:
            # Match the MNIST analysis notebook's floating-point and INT8 exports.
            model = nn.Sequential(OrderedDict([
                ("flatten", nn.Flatten()),
                ("fc1", nn.Linear(28 * 28, 128)),
                ("relu1", nn.ReLU()),
                ("fc2", nn.Linear(128, 64)),
                ("relu2", nn.ReLU()),
                ("fc3", nn.Linear(64, 10)),
            ]))
        else:
            model = MNISTCNN(1, 10)
    elif "conv1.weight" in state:
        model = CIFAR10BaselineCNN()
    else:
        model = CIFAR10CNN().to(memory_format=torch.channels_last)
    if any(key.endswith("._packed_params._packed_params") for key in state):
        model = torch.ao.quantization.quantize_dynamic(model.eval(), {nn.Linear}, dtype=torch.qint8)
    model.load_state_dict(state)
    return model.eval()


def measure(dataset, checkpoint, iterations, threads):
    import psutil
    import torch

    torch.set_num_threads(threads)
    model = load_model(dataset, checkpoint)
    shape = {
        "mnist": (1, 1, 28, 28),
        "cifar10": (1, 3, 32, 32),
        "uci_har": (1, 9, 128),
    }[dataset]
    inputs = torch.zeros(shape)
    gc.collect()
    process = psutil.Process()
    start = Event()
    stop = Event()
    rss_before = 0
    peak_rss = 0

    def sample():
        nonlocal peak_rss
        start.wait()
        while not stop.wait(0.001):
            peak_rss = max(peak_rss, process.memory_info().rss)

    sampler = Thread(target=sample)
    sampler.start()
    try:
        before = process.memory_info()
        rss_before = peak_rss = before.rss
        start.set()
        with torch.inference_mode():
            for _ in range(iterations):
                model(inputs)
        after = process.memory_info()
    finally:
        stop.set()
        start.set()
        sampler.join()

    peak_rss = max(peak_rss, after.rss)
    # Windows reports the process lifetime high-water mark. A new high here
    # belongs to the inference window, including runtime allocations.
    if getattr(after, "peak_wset", 0) > getattr(before, "peak_wset", 0):
        peak_rss = max(peak_rss, after.peak_wset)

    mib = 1024 ** 2
    return {
        "dataset": dataset,
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "rss_before_inference_mib": round(rss_before / mib, 2),
        "peak_rss_during_inference_mib": round(peak_rss / mib, 2),
        "peak_increase_mib": round((peak_rss - rss_before) / mib, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mnist", "cifar10", "uci_har"])
    parser.add_argument("--models-dir", type=Path, help="Measure a specific dataset's checkpoint directory.")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "followup" / "inference_ram.json")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.iterations < 1 or args.threads < 1:
        parser.error("--iterations and --threads must be positive.")
    if (args.models_dir or args.worker) and not args.dataset:
        parser.error("--dataset is required for an explicit checkpoint directory.")
    if args.dataset == "uci_har" and not (args.models_dir or args.worker):
        parser.error("UCI HAR requires an explicit checkpoint directory.")
    if args.worker:
        print(json.dumps(measure(args.dataset, args.worker, args.iterations, args.threads)))
        return

    measurements = []
    for dataset in ([args.dataset] if args.dataset else ["mnist", "cifar10"]):
        directory = args.models_dir or ROOT / dataset / "models"
        paths = sorted(directory.glob("*.pt"))
        if args.models_dir is None:
            baseline = "baseline_model.pt" if dataset == "mnist" else "baseline_tuned_model.pt"
            paths = [path for path in paths if path.name == baseline or path.name.startswith(
                ("pruned_", "quantized_", "combined_")
            )]
        if not paths:
            parser.error(f"No checkpoints found in {directory}")
        for checkpoint in paths:
            print(f"Measuring {dataset}: {checkpoint.name}", flush=True)
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--dataset", dataset,
                 "--worker", str(checkpoint.resolve()), "--iterations", str(args.iterations),
                 "--threads", str(args.threads)],
                check=True, stdout=subprocess.PIPE, text=True,
            )
            measurements.append(json.loads(result.stdout))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"batch_size": 1, "iterations": args.iterations, "torch_threads": args.threads,
              "rss_sample_interval_ms": 1, "models": measurements}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
