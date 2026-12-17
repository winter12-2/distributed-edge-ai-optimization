"""Select the centralized ladder on validation, then score only locked models."""
import argparse
import csv
import platform
from statistics import mean, stdev

import numpy as np
import torch

import har_config as C
import har_data as D
import har_edge as E
import har_metrics as M
import har_plots as P
from run_fast_track import BENCHMARK, digest, evaluate_test, read_json, write_csv
from train_ladder import (FAST, FIG, OUT, RECIPES, ROOT, config, matched_split,
                          reload_model, run_dir)


def choose(scores):
    """Scores are final validation macro-F1 fractions in seed order."""
    winner = max((key for key in scores if key.startswith("C_")),
                 key=lambda key: (mean(scores[key]), -float(key[2:])))
    gains = [100 * (c - b) for c, b in zip(scores[winner], scores["B"], strict=True)]
    return dict(selected_c=winner, validation_macro_f1=scores,
                c_minus_b_pp=gains, mean_gain_pp=mean(gains), sample_sd_pp=stdev(gains),
                compression_base=winner if mean(gains) > stdev(gains) else "B")


def select(splits):
    if list(splits) != C.SEEDS:
        raise ValueError("Selection requires all matched seeds in order")
    scores = {name: [] for name in RECIPES}
    records = {}
    for seed, split in splits.items():
        records[str(seed)] = {}
        for candidate in RECIPES:
            folder = run_dir(candidate, seed)
            saved = read_json(folder / "config.json")
            expected = config(candidate, seed, split)
            with (folder / "history.csv").open(newline="") as stream:
                history = list(csv.DictReader(stream))
            score = read_json(folder / "val_metrics.json")["macro_f1"]
            steps = (len(split["train"]["y"]) + expected["batch_size"] - 1) // expected["batch_size"]
            if (any(saved[k] != v for k, v in expected.items())
                    or saved["checkpoint_sha256"] != digest(folder / "model.pt")
                    or len(history) != expected["epochs"]
                    or any(int(h["epoch"]) != i or
                           ("scheduler" in expected and int(h["updates"]) != i * steps)
                           for i, h in enumerate(history, start=1))
                    or float(history[-1]["val_macro_f1"]) != score):
                raise ValueError(f"Invalid or incomplete run: {folder}")
            scores[candidate].append(score)
            records[str(seed)][candidate] = saved
    decision = choose(scores)
    lock = dict(seeds=C.SEEDS, **decision, runs=records, benchmark=BENCHMARK,
                baseline_lock_sha256=digest(FAST / "evaluation_lock.json"))
    path = OUT / "evaluation_lock.json"
    if path.exists():
        if read_json(path) != lock:
            raise ValueError("Selection or artifacts changed since lock. Refusing to reuse test data.")
    elif (OUT / "test_predictions").exists():
        raise ValueError("Test predictions exist without a matching lock")
    else:
        M.save_json(path, lock)
    print(decision, flush=True)
    return lock


def measure(folder, model):
    path = folder / "benchmark.json"
    if path.exists():
        stats = read_json(path)
        if stats["checkpoint_sha256"] != digest(folder / "model.pt"):
            raise ValueError(f"Stale benchmark for {folder}")
        return stats
    export = folder / "inference.pt"
    E.save_export(export, model)
    restored = E.load_export(export)
    macs = E.mac_counts(restored, C.WINDOW_LEN)
    stats = dict(checkpoint_sha256=digest(folder / "model.pt"),
                 serialized_bytes=export.stat().st_size, estimated_macs=sum(macs.values()),
                 per_layer_macs=macs, processor=platform.processor(),
                 **E.benchmark(export, restored, C.WINDOW_LEN, **BENCHMARK))
    M.save_json(path, stats)
    return stats


def evaluate(lock, splits):
    baseline = read_json(FAST / "test_details.json")["runs"]
    rows, differences, details = [], [], {}
    for seed, split in splits.items():
        test = split["test"]
        predictions = {}
        details[seed] = {}
        for name, candidate in [("A", "fp32"), ("B", "B"), ("C", lock["selected_c"]), ("RF", "rf")]:
            if name in ("A", "RF"):
                saved = baseline[str(seed)][candidate]
                stats, metrics = saved["accounting"], saved["test"]
                cached = M.load_predictions(FAST / "test_predictions" / candidate / f"seed{seed}.csv")
                if (not np.array_equal(cached["y_true"], test["y"])
                        or not np.array_equal(cached["subject"], test["subject"])
                        or M.macro_f1(test["y"], cached["y_pred"]) != metrics["macro_f1"]):
                    raise ValueError(f"Baseline predictions mismatch for {name}, seed {seed}")
                predictions[name] = cached["y_pred"]
            else:
                folder = run_dir(candidate, seed)
                model = reload_model(folder)
                path = OUT / "test_predictions" / candidate / f"seed{seed}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                predictions[name], metrics = evaluate_test(model, name, test, path)
                record = lock["runs"][str(seed)][candidate]
                stats = dict(**record["params"], **measure(folder, model),
                             val_macro_f1=read_json(folder / "val_metrics.json")["macro_f1"])
            details[seed][name] = metrics
            interval = metrics["participant_bootstrap"]
            rows.append(dict(seed=seed, method=name, test_macro_f1=metrics["macro_f1"],
                             test_accuracy=metrics["accuracy"], ci95_low=interval["ci95_low"],
                             ci95_high=interval["ci95_high"], **metrics["per_class_f1"],
                             **{key: stats.get(key) for key in RESOURCE_KEYS}))
            print(seed, name, metrics["macro_f1"], flush=True)
        for new, old in [("B", "A"), ("C", "B")]:
            paired = M.paired_participant_bootstrap(test["y"], predictions[new],
                                                    predictions[old], test["subject"])
            val = {r["method"]: r["val_macro_f1"] for r in rows if r["seed"] == seed}
            differences.append(dict(seed=seed, comparison=f"{new}-{old}",
                                    validation_delta_pp=100 * (val[new] - val[old]),
                                    test_delta_pp=100 * paired["diff_macro_f1"],
                                    ci95_low_pp=100 * paired["ci95_low"],
                                    ci95_high_pp=100 * paired["ci95_high"]))
    write_csv(OUT / "per_seed.csv", rows)
    write_csv(OUT / "paired.csv", differences)
    M.save_json(OUT / "test_details.json", details)
    summarize(rows, differences)
    P.ladder_figures(details, FIG)


RESOURCE_KEYS = ("val_macro_f1", "total_params", "classifier_share", "estimated_macs",
                 "serialized_bytes", "latency_median_ms", "latency_p95_ms",
                 "peak_rss_during_inference_mib")


def summarize(rows, differences):
    summary = []
    previous = None
    for method in ("A", "B", "C", "RF"):
        runs = [r for r in rows if r["method"] == method]
        result = {"method": method}
        for key in ("test_macro_f1", "test_accuracy", *RESOURCE_KEYS):
            values = [r[key] for r in runs if r[key] is not None]
            if values:
                result[key] = mean(values)
                if key in ("val_macro_f1", "test_macro_f1", "test_accuracy"):
                    result[key + "_sd"] = stdev(values)
        if method in ("B", "C"):
            deltas = [d["test_delta_pp"] for d in differences if d["comparison"].startswith(method)]
            result.update(comparison=f"{method}-{previous}", test_delta_pp=mean(deltas),
                          test_delta_sd_pp=stdev(deltas))
        previous = method
        summary.append(result)
    write_csv(OUT / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Score the locked selection and benchmark.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = D.load_raw()
    D.verify_dataset(raw)
    splits = {seed: matched_split(raw, seed) for seed in C.SEEDS}
    lock = select(splits)
    if args.evaluate:
        evaluate(lock, splits)
