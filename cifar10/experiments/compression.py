"""Run quantization and physical channel pruning for the tuned CIFAR-10 CNN."""

from pathlib import Path
import sys

# Direct scripts must import the standard-library compression package from Python.
if not __package__:
    script_dir = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0]).resolve() == script_dir:
        sys.path.pop(0)
    sys.path.insert(0, str(script_dir.parents[1]))

from torch.utils.data import Subset
from torchvision.datasets import CIFAR10

from cifar10.baseline_cifar10 import CIFAR10_WIDTHS, ROOT, cifar10_transform, tuned_split_indices
from cifar10.channel_pruning import compact_uniform
from cifar10.tuned_checkpoint import TUNED_CHECKPOINT, load_tuned_model
from compression_benchmark import CompressionBenchmark, run_cli


def dataset(train):
    data = CIFAR10(ROOT / "data", train=train, download=True, transform=cifar10_transform(train=train))
    if train:
        train_indices, _ = tuned_split_indices(len(data))
        return Subset(data, train_indices)
    return data


BENCHMARK = CompressionBenchmark(
    "CIFAR-10", TUNED_CHECKPOINT, load_tuned_model, dataset, compact_uniform, CIFAR10_WIDTHS,
)


if __name__ == "__main__":
    run_cli(BENCHMARK)
