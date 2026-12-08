"""Plot multi-seed accuracy, inference RAM, and federated pilot benchmarks."""

import sys

from report_results import main as report_main


def main(argv=None):
    report_main(["benchmarks", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
