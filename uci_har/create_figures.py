"""Rebuild the HAR plots from the local dataset and saved experiment results."""
import argparse
import csv
import json
from pathlib import Path

import har_config as C
import har_data as D
import har_plots as P


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path, *measurements):
    with path.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    for row in records:
        for key in ("epoch", "seed"):
            if key in row:
                row[key] = int(row[key])
        for key in measurements:
            if row[key]:
                row[key] = float(row[key])
    return records


GROUPS = ("data", "rung_a", "ladder_curves", "ladder", "fast_track", "compression", "federated")


def regenerate(directory, groups=GROUPS, *, results=C.DEFAULT_OUT_DIR,
               data_dir=C.DEFAULT_DATA_DIR, fed_dir=None, fast_dir=None, seeds=C.SEEDS):
    pilot = directory / "fast_track"
    ladder = results / "ladder"
    if "data" in groups:
        raw = D.load_raw(data_dir, use_cache=False)
        manifest = D.read_manifest(results, seeds[0])
        for folder in (directory, pilot):
            P.class_counts_by_split(raw, manifest, folder / "data_class_counts_by_split.png")
            P.windows_by_participant(raw, manifest, folder / "data_windows_by_participant.png")
            P.example_windows(raw, folder / "data_example_windows.png")

    if "rung_a" in groups:
        for seed in seeds:
            participants = D.read_manifest(results, seed)["val_participants"]
            history = read_json(results / "rung_a" / f"seed{seed}" / "history.json")
            name = f"rung_a_curves_seed{seed}.png"
            title = f"Rung A, seed {seed}"
            P.training_curves(history, directory / name, f"{title} (validation participants {participants})")
            P.training_curves(history, pilot / name, title)

    if "ladder_curves" in groups:
        for seed in seeds:
            paths = sorted(ladder.glob(f"*/seed{seed}/history.csv"))
            if not paths:
                raise FileNotFoundError(f"No ladder histories for seed {seed} in {ladder}")
            for path in paths:
                candidate = path.parent.parent.name
                history = rows(path, "train_loss", "val_loss", "val_macro_f1")
                title = f"UCI HAR   |   {candidate.replace('_', ' peak LR ')}   |   seed {seed}"
                P.training_curves(history, directory / "ladder" / f"{candidate}_seed{seed}.png", title)

    if "ladder" in groups:
        P.ladder_figures(read_json(ladder / "test_details.json"), directory / "ladder")

    if "fast_track" in groups:
        fast = fast_dir or results / "fast_track"
        display_seed = read_json(fast / "evaluation_lock.json")["display_seed"]
        P.fast_track_figures(
            rows(fast / "test_summary.csv", "test_macro_f1", "serialized_bytes", "latency_median_ms",
                 "latency_p95_ms", "peak_rss_during_inference_mib"),
            read_json(fast / "test_details.json")["runs"][str(display_seed)],
            rows(fast / "pruning_validation.csv", "keep_ratio", "val_macro_f1"),
            read_json(fast / "communication_estimate.json"), display_seed, pilot,
        )

    if "compression" in groups:
        compression = results / "compression"
        P.compression_figures(rows(compression / "summary.csv"),
                              rows(compression / "recovery.csv", "val_macro_f1"),
                              ladder / "summary.csv", directory / "compression")

    if "federated" in groups:
        fed = fed_dir or results / "federated"
        P.federated_figures(fed, read_json(fed / "evaluation_lock.json"), directory / "federated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--fig-dir", type=Path, default=C.DEFAULT_FIG_DIR)
    parser.add_argument("--results-dir", type=Path, default=C.DEFAULT_OUT_DIR)
    parser.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    parser.add_argument("--fed-dir", type=Path, help="Override the federated results folder")
    parser.add_argument("--fast-dir", type=Path, help="Override the fast-track results folder")
    parser.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS,
                        help="Seeds for training curves and first seed for the data split plots")
    args = parser.parse_args()
    regenerate(args.fig_dir, args.only, results=args.results_dir, data_dir=args.data_dir,
               fed_dir=args.fed_dir, fast_dir=args.fast_dir, seeds=args.seeds)
