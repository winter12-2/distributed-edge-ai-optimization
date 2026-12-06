"""Generate dataset, federated, and follow-up reports from saved experiment results."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
FEDERATED_UPDATES = {"all": (2, 3), "partitions": (2,), "client-selection": (3,)}


def add_directory_options(parser):
    parser.add_argument("--results-dir", type=Path, help="Directory containing saved experiment results.")
    parser.add_argument("--output-dir", type=Path, help="Directory for generated figures.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="report", required=True)
    dataset = commands.add_parser("dataset", help="Report MNIST or CIFAR-10 compression and communication results.")
    dataset.add_argument("dataset", choices=("mnist", "cifar10"))
    dataset.add_argument("--federated", action="store_true", help="Also render both CIFAR-10 federated suites.")
    add_directory_options(dataset)

    federated = commands.add_parser("federated", help="Report the CIFAR-10 federated comparisons.")
    federated.add_argument("--suite", choices=FEDERATED_UPDATES, default="all")
    add_directory_options(federated)

    benchmarks = commands.add_parser("benchmarks", help="Report multi-seed accuracy, inference RAM, and the pilot.")
    add_directory_options(benchmarks)
    benchmarks.add_argument("--federated-dir", type=Path, help="Directory containing the full-data pilot's results.")
    args = parser.parse_args(argv)
    if args.report == "dataset" and args.federated and args.dataset != "cifar10":
        dataset.error("--federated is available for CIFAR-10.")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    import matplotlib

    matplotlib.use("Agg")

    if args.report == "dataset":
        from reporting.dataset import report_dataset

        results = args.results_dir or ROOT / args.dataset / "results"
        figures = ROOT / args.dataset / "figures"
        report_dataset(args.dataset, results, args.output_dir or figures / "analysis",
                       include_federated_tables=not args.federated)
        if args.federated:
            from reporting.federated import report_federated

            report_federated(results, args.output_dir or figures, FEDERATED_UPDATES["all"])
    elif args.report == "federated":
        from reporting.federated import report_federated

        results = args.results_dir or ROOT / "cifar10" / "results"
        output = args.output_dir or ROOT / "cifar10" / "figures"
        report_federated(results, output, FEDERATED_UPDATES[args.suite])
    else:
        from reporting.benchmarks import report_benchmarks

        results = args.results_dir or ROOT / "results" / "followup"
        output = args.output_dir or ROOT / "figures" / "followup"
        pilot = args.federated_dir or results / "federated_s42_r30"
        report_benchmarks(results, output, pilot)


if __name__ == "__main__":
    main()
