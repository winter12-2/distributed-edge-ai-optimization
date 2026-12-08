"""Train the MNIST baseline and run compression and federated benchmarks."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

COMMANDS = [
    ["baseline_mnist.py"],
    ["experiments/compression.py", "quantize"],
    ["experiments/compression.py", "prune"],
    ["experiments/compression.py", "prune_int8"],
    ["federated_simulation.py"],
]


def main():
    python = sys.executable

    for command in COMMANDS:
        print("\n" + "=" * 80)
        print(f"Running {' '.join(command)}", flush=True)
        print("=" * 80)
        subprocess.run([python, *command], cwd=PROJECT_ROOT, check=True)

    print("\nAll scripts completed successfully.")


if __name__ == "__main__":
    main()
