"""Compatibility command for the CIFAR-10 federated report."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report_results import main as report_main


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--update3", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    suite = "client-selection" if args.update3 else "partitions"
    report_main(["federated", "--suite", suite, *remaining])


if __name__ == "__main__":
    main()
