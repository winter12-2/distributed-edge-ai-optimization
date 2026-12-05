"""Run quantization and channel masking for the MNIST CNN."""

from pathlib import Path
import sys

# Direct scripts must import the standard-library compression package from Python.
if not __package__:
    script_dir = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0]).resolve() == script_dir:
        sys.path.pop(0)
    sys.path.insert(0, str(script_dir.parents[1]))

import torch
from torch import nn
from torch.nn.utils import prune

from compression_benchmark import CompressionBenchmark, run_cli
from mnist.baseline_mnist import CNN, ROOT, mnist_dataset


def load_baseline(checkpoint):
    model = CNN(1, 10)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model


def mask_channels(model, amount):
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            prune.ln_structured(layer, "weight", amount=amount, n=1, dim=0)
    return model, None


BENCHMARK = CompressionBenchmark(
    "MNIST", ROOT / "models" / "baseline_model.pt", load_baseline,
    lambda train: mnist_dataset(train=train), mask_channels,
)


if __name__ == "__main__":
    run_cli(BENCHMARK)
