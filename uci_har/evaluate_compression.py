"""Lock all paired recovery runs before test scoring and fresh-process profiling."""
import argparse
import csv
import platform
import time
from statistics import mean, stdev

import numpy as np
import torch

import har_config as C
import har_data as D
import har_edge as E
import har_metrics as M
from run_fast_track import BENCHMARK, digest, evaluate_test, read_json, write_csv
from train_compression import (BASE, DENSE, FIG, INT8, LADDER, METHODS, OUT, PRUNED,
                               RECOVERY, matched_split, settings, verify)

PAIRS = ((INT8, BASE), (PRUNED, DENSE))
FIELDS = ("val_macro_f1", "test_macro_f1", "test_accuracy", "total_params",
          "estimated_macs", "serialized_bytes", "latency_median_ms", "latency_p95_ms",
          "peak_rss_during_inference_mib", "peak_increase_mib")


def recovery_rows(folder, record):
    rows = []
    for name in (DENSE, PRUNED):
        with (folder / name / "history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        if ([int(h["epoch"]) for h in history] != list(range(1, RECOVERY["epochs"] + 1))
                or float(history[-1]["val_macro_f1"]) != record["models"][name]["val_macro_f1"]):
            raise ValueError(f"Invalid history for {folder / name}")
        schedule = [(int(h["updates"]), float(h["lr"])) for h in history]
        if name == DENSE:
            matched = schedule
            initial = record["models"][BASE]["val_macro_f1"]
        else:
            if schedule != matched:
                raise ValueError("Recovery schedules differ")
            initial = record["before_recovery"]["macro_f1"]
        values = [initial] + [float(h["val_macro_f1"]) for h in history]
        for epoch, score in enumerate(values):
            rows.append(dict(seed=record["settings"]["seed"], method=name, epoch=epoch,
                             val_macro_f1=score))
    return rows


def lock_runs(splits):
    if sorted(splits) != C.SEEDS:
        raise ValueError("All three seeds required")
    runs, curves = {}, []
    for seed, split in splits.items():
        folder = OUT / f"seed{seed}"
        record = verify(folder, settings(seed, split))
        if not 0 <= record["max_masked_logit_error"] <= 1e-5:
            raise ValueError("Masked logits failed verification")
        curves.extend(recovery_rows(folder, record))
        runs[str(seed)] = record
    lock = dict(runs=runs, benchmark=BENCHMARK, prediction_batch_size=512,
                min_saving=0.25, min_mean_delta_pp=-1.0, processor=platform.processor(),
                platform=platform.platform(), bootstrap_samples=C.N_BOOTSTRAP,
                bootstrap_seed=C.BOOTSTRAP_SEED)
    path = OUT / "evaluation_lock.json"
    if path.exists():
        if read_json(path) != lock:
            raise ValueError("Compression artifacts or settings differ from evaluation lock")
    elif any(OUT.glob("seed*/*/test_predictions.csv")):
        raise ValueError("Cached predictions without lock")
    else:
        M.save_json(path, lock)
    write_csv(OUT / "recovery.csv", curves)
    return lock, curves


def paired_row(seed, method, reference, test, predictions, stats):
    pair = M.paired_participant_bootstrap(test["y"], predictions[method],
                                          predictions[reference], test["subject"])
    return dict(seed=seed, method=method, reference=reference,
                delta_pp=100 * pair["diff_macro_f1"],
                ci95_low_pp=100 * pair["ci95_low"], ci95_high_pp=100 * pair["ci95_high"],
                byte_saving=1 - stats[method]["serialized_bytes"] / stats[reference]["serialized_bytes"],
                parameter_saving=1 - stats[method]["total_params"] / stats[reference]["total_params"])


def summarize(rows, pairs, lock):
    summary = []
    for name in METHODS:
        runs = [r for r in rows if r["method"] == name]
        row = dict(method=name)
        for field in FIELDS:
            row[field] = mean(r[field] for r in runs)
        row["test_macro_f1_sd"] = stdev(r["test_macro_f1"] for r in runs)
        comparisons = [p for p in pairs if p["method"] == name]
        if comparisons:
            row.update(reference=comparisons[0]["reference"],
                       mean_delta_pp=mean(p["delta_pp"] for p in comparisons),
                       sd_delta_pp=stdev(p["delta_pp"] for p in comparisons),
                       byte_saving=mean(p["byte_saving"] for p in comparisons),
                       parameter_saving=mean(p["parameter_saving"] for p in comparisons))
            if name == PRUNED:
                row["pruning_target_met"] = (
                    row["mean_delta_pp"] >= lock["min_mean_delta_pp"] and
                    all(min(p["byte_saving"], p["parameter_saving"]) >= lock["min_saving"]
                        for p in comparisons))
        summary.append(row)
    return summary


def evaluate(splits, lock, curves):
    rows, pairs, details = [], [], {}
    ladder = read_json(LADDER / "test_details.json")
    for seed, split in splits.items():
        test = split["test"]
        record = lock["runs"][str(seed)]
        stats = record["models"]
        predictions, details[seed] = {}, {}
        for name in METHODS:
            folder = OUT / f"seed{seed}" / name
            path = folder / "inference.pt"
            model = E.load_export(path)
            if name == BASE:
                # Never run the original ladder checkpoint on the official split again.
                candidate = record["settings"]["candidate"]
                cached = M.load_predictions(LADDER / "test_predictions" / candidate / f"seed{seed}.csv")
                scores = ladder[str(seed)]["C"]
                if (not np.array_equal(cached["y_true"], test["y"])
                        or not np.array_equal(cached["subject"], test["subject"])
                        or M.macro_f1(test["y"], cached["y_pred"]) != scores["macro_f1"]):
                    raise ValueError("Mismatched ladder predictions")
                predictions[name] = cached["y_pred"]
            else:
                predictions[name], scores = evaluate_test(model, name, test, folder / "test_predictions.csv")
            details[seed][name] = scores
            bench = folder / "benchmark.json"
            if not bench.exists():
                M.save_json(bench, E.benchmark(path, model, C.WINDOW_LEN, **lock["benchmark"]))
            values = {**stats[name], **read_json(bench),
                      "test_macro_f1": scores["macro_f1"], "test_accuracy": scores["accuracy"]}
            interval = scores["participant_bootstrap"]
            rows.append(dict(seed=seed, method=name, **{key: values[key] for key in FIELDS},
                             ci95_low=interval["ci95_low"], ci95_high=interval["ci95_high"],
                             **scores["per_class_f1"]))
            print(seed, name, scores["macro_f1"], flush=True)
        for method, reference in PAIRS:
            pairs.append(paired_row(seed, method, reference, test, predictions, stats))
    summary = summarize(rows, pairs, lock)
    write_csv(OUT / "per_seed.csv", rows)
    write_csv(OUT / "paired.csv", pairs)
    write_csv(OUT / "summary.csv", summary)
    M.save_json(OUT / "test_details.json", details)
    from har_plots import compression_figures
    compression_figures(summary, curves, LADDER / "summary.csv", FIG)


@torch.inference_mode()
def interleaved_latency(lock):
    """Independent sensitivity check. Rotate the starting model each iteration."""
    inputs = torch.zeros(1, len(C.CHANNELS), C.WINDOW_LEN)
    protocol = lock["benchmark"]
    warmup = protocol["warmup"]
    rows = []
    for seed in C.SEEDS:
        models = [E.load_export(OUT / f"seed{seed}" / name / "inference.pt") for name in METHODS]
        samples = {name: [] for name in METHODS}
        for iteration in range(warmup + protocol["timings"]):
            for offset in range(len(models)):
                index = (iteration + offset) % len(models)
                start = time.perf_counter_ns()
                models[index](inputs)
                elapsed = time.perf_counter_ns() - start
                if iteration >= warmup:
                    samples[METHODS[index]].append(elapsed / 1e6)
        for method, values in samples.items():
            rows.append(dict(seed=seed, method=method, latency_median_ms=np.median(values),
                             latency_p95_ms=np.percentile(values, 95)))
    write_csv(OUT / "interleaved_latency.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Evaluate and profile after locking.")
    parser.add_argument("--check-latency", action="store_true", help="Time synthetic inputs in rotation.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = D.load_raw()
    D.verify_dataset(raw)
    splits = {seed: matched_split(raw, seed) for seed in C.SEEDS}
    lock, curves = lock_runs(splits)
    if args.evaluate:
        evaluate(splits, lock, curves)
    if args.check_latency:
        interleaved_latency(lock)
