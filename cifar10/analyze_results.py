"""Compatibility command for the CIFAR-10 dataset report."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report_results import main as report_main


def main(argv=None):
    report_main(["dataset", "cifar10", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
