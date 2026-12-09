"""Run Steps 4–7 from trained Rung A and random forest artifacts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import platform

import numpy as np
import sklearn
import torch

import har_config as C
import har_data as D
import har_edge as E
import har_metrics as M
import har_plots as P
from har_model import RungA, param_report
from train_rung_a import predict

METHODS = ("fp32", "classifier_int8", "rf")
KEEP_CHANNELS = (16, 12, 8)
DISPLAY_SEED = 42
BENCHMARK = {"warmup": 20, "timings": 100, "ram_forwards": 500, "threads": 1}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict_classes(model, method, split):
    if method == "rf":
        return model.predict(split["features"])
    return predict(model, split["X"]).argmax(1).numpy()


def artifact_paths(baselines, output, seed):
    return {
        "trained_fp32": baselines / "rung_a" / f"seed{seed}" / "model_epoch5.pt",
        "rf": baselines / "rf" / f"seed{seed}" / "model.pkl",
        "fp32": output / "exports" / f"seed{seed}" / "fp32" / "model.pt",
        "classifier_int8": output / "exports" / f"seed{seed}" / "classifier_int8" / "model.pt",
    }


def prepare_run(seed, split, baselines, paths, backend, create_exports):
    # Earlier trainers saved torch.__version__ as a TorchVersion string subclass.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(paths["trained_fp32"], map_location="cpu", weights_only=True)
    rf_config = read_json(paths["rf"].with_name("config.json"))
    manifest_hash = split["manifest"]["manifest_sha256"]
    for config in (checkpoint["config"], rf_config):
        if config["manifest_sha256"] != manifest_hash or config["seed"] != seed:
            raise ValueError(f"Seed {seed}: model artifact does not match its manifest")

    if create_exports:
        model = RungA().eval()
        model.load_state_dict(checkpoint["state_dict"])
        E.save_export(paths["fp32"], model)
        E.save_export(paths["classifier_int8"], E.classifier_int8(model, backend), backend)

    models = {method: E.load_export(paths[method]) for method in METHODS[:2]}
    # The forest must be a trusted local artifact produced by train_rf.py.
    with paths["rf"].open("rb") as stream:
        models["rf"] = pickle.load(stream)
    params = param_report(models["fp32"])
    macs = E.mac_counts(models["fp32"], C.WINDOW_LEN)
    shares = {name: count / params["total_params"] for name, count in params["per_layer_params"].items()}
    classifier = models["fp32"].classifier
    layer_sizes = {name: count * 4 for name, count in params["per_layer_params"].items()}
    layer_sizes["classifier"] = classifier.weight.numel() + 4 * classifier.bias.numel()
    accounting = {
        "fp32": {
            **params,
            "per_layer_parameter_share": shares,
            "per_layer_macs": macs,
            "estimated_macs": sum(macs.values()),
            "serialized_bytes": paths["fp32"].stat().st_size,
        },
        "classifier_int8": {
            "total_params": params["total_params"],
            "estimated_macs": sum(macs.values()),
            "per_layer_macs": macs,
            "per_layer_parameter_share": shares,
            "per_layer_weight_and_bias_bytes_excluding_quantization_metadata": layer_sizes,
            "serialized_bytes": paths["classifier_int8"].stat().st_size,
        },
        "rf": {
            "serialized_bytes": paths["rf"].stat().st_size,
            "trees": len(models["rf"].estimators_),
            "nodes": sum(estimator.tree_.node_count for estimator in models["rf"].estimators_),
        },
    }
    hashes = {key: digest(path) for key, path in paths.items()}
    hashes["rf_config"] = digest(paths["rf"].with_name("config.json"))
    hashes["normalization"] = digest(D.norm_path(baselines, seed))
    return models, accounting, {"manifest_sha256": manifest_hash, "artifacts_sha256": hashes}


def validation_sweep(model, val, seed):
    rows = []
    for keep in KEEP_CHANNELS:
        compact, channels, error = E.prune_second_layer(model, keep, torch.from_numpy(val["X"][:16]))
        predicted = predict_classes(compact, "fp32", val)
        rows.append({
            "seed": seed,
            "keep_ratio": keep / KEEP_CHANNELS[0],
            "channels_kept": keep,
            "selected_channels": channels,
            "total_params": param_report(compact)["total_params"],
            "val_macro_f1": M.macro_f1(val["y"], predicted),
            "masked_logit_max_abs_diff": error,
        })
    return rows


def evaluate_test(model, method, split, path):
    if path.exists():
        cached = M.load_predictions(path)
        if not (np.array_equal(cached["y_true"], split["y"])
                and np.array_equal(cached["subject"], split["subject"])):
            raise ValueError(f"Saved predictions do not match the official test split: {path}")
        predicted = cached["y_pred"]
    else:
        predicted = predict_classes(model, method, split)
        pending = path.with_suffix(".tmp")
        M.save_predictions(pending, split["y"], predicted, split["subject"])
        pending.replace(path)
    metrics = M.evaluate(split["y"], predicted, split["subject"])
    metrics["participant_bootstrap"] = M.participant_bootstrap(split["y"], predicted, split["subject"])
    return predicted, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    parser.add_argument("--baselines-dir", type=Path, default=C.DEFAULT_OUT_DIR)
    parser.add_argument("--out-dir", type=Path, default=C.DEFAULT_OUT_DIR / "fast_track")
    parser.add_argument("--fig-dir", type=Path, default=C.DEFAULT_FIG_DIR / "fast_track")
    args = parser.parse_args()

    torch.set_num_threads(BENCHMARK["threads"])
    engines = torch.backends.quantized.supported_engines
    backend = next((name for name in ("x86", "onednn", "fbgemm", "qnnpack") if name in engines), None)
    if backend is None:
        raise RuntimeError(f"No PyTorch dynamic quantization CPU backend available: {engines}")
    raw = D.load_raw(args.data_dir)
    D.verify_dataset(raw)
    fingerprint = D.dataset_fingerprint(args.data_dir)
    lock_path = args.out_dir / "evaluation_lock.json"
    prior_lock = read_json(lock_path) if lock_path.exists() else None
    if prior_lock is None and (args.out_dir / "test_predictions").exists():
        raise ValueError("Use a new output directory for test predictions without a matching lock")
    lock = {
        "dataset_fingerprint": fingerprint,
        "methods": list(METHODS),
        "quantized_backend": backend,
        "torch_version": str(torch.__version__),
        "sklearn_version": sklearn.__version__,
        "benchmark": BENCHMARK,
        "pruning": {"split": "validation", "rule": "second convolution filter L1", "keep": list(KEEP_CHANNELS)},
        "display_seed": DISPLAY_SEED,
        "runs": {},
    }

    runs = {}
    for seed in C.SEEDS:
        split = D.load_split(seed, args.data_dir, args.baselines_dir, raw=raw)
        if split["manifest"]["dataset_fingerprint"] != fingerprint:
            raise ValueError(f"Seed {seed}: dataset fingerprint does not match its manifest")
        paths = artifact_paths(args.baselines_dir, args.out_dir, seed)
        models, accounting, provenance = prepare_run(
            seed, split, args.baselines_dir, paths, backend, create_exports=prior_lock is None
        )
        lock["runs"][str(seed)] = provenance
        runs[seed] = (split, paths, models, accounting)
    if prior_lock is not None and lock != prior_lock:
        raise ValueError("The test evaluation configuration or artifacts changed. Use a new output directory.")

    sweeps, rows, details, comparisons = [], [], {}, {}
    for seed, (split, paths, models, accounting) in runs.items():
        print(f"Seed {seed}: validating compression and measuring host CPU performance", flush=True)
        val = split["val"]
        details[str(seed)] = {}
        for method, model in models.items():
            predicted = predict_classes(model, method, val)
            stats = accounting[method]
            stats["val_macro_f1"] = M.macro_f1(val["y"], predicted)
            if method != "rf":
                stats.update(E.benchmark(paths[method], model, C.WINDOW_LEN, **BENCHMARK))
        sweeps.extend(validation_sweep(models["fp32"], val, seed))
    communication = E.upload_estimate(RungA(), uploaders=len(runs[DISPLAY_SEED][0]["manifest"]["train_participants"]))
    M.save_json(args.out_dir / "communication_estimate.json", communication)
    M.save_json(args.out_dir / "pruning_validation.json", sweeps)
    write_csv(args.out_dir / "pruning_validation.csv", sweeps)

    if prior_lock is None:
        M.save_json(lock_path, lock)
    print("Configuration locked. Evaluating official test participants.", flush=True)
    for seed, (split, _, models, accounting) in runs.items():
        test = split["test"]
        predictions = {}
        for method, model in models.items():
            path = args.out_dir / "test_predictions" / method / f"seed{seed}.csv"
            predicted, metrics = evaluate_test(model, method, test, path)
            predictions[method] = predicted
            stats = accounting[method]
            details[str(seed)][method] = {"accounting": stats, "test": metrics}
            interval = metrics["participant_bootstrap"]
            rows.append({
                "seed": seed,
                "method": method,
                "manifest_sha256": split["manifest"]["manifest_sha256"],
                "test_macro_f1": metrics["macro_f1"],
                "test_accuracy": metrics["accuracy"],
                "test_macro_f1_ci95_low": interval["ci95_low"],
                "test_macro_f1_ci95_high": interval["ci95_high"],
                **{key: value for key, value in stats.items() if not isinstance(value, dict)},
            })
            print(f"  seed {seed} {method}: test macro-F1 {metrics['macro_f1']:.4f}", flush=True)
        comparisons[str(seed)] = M.paired_participant_bootstrap(
            test["y"], predictions["classifier_int8"], predictions["fp32"], test["subject"]
        )
        history = read_json(args.baselines_dir / "rung_a" / f"seed{seed}" / "history.json")
        P.training_curves(history, args.fig_dir / f"rung_a_curves_seed{seed}.png", f"Rung A, seed {seed}")

    write_csv(args.out_dir / "test_summary.csv", rows)
    M.save_json(args.out_dir / "test_details.json", {
        "host": {"platform": platform.platform(), "processor": platform.processor(), **BENCHMARK},
        "runs": details,
        "int8_minus_fp32_participant_bootstrap": comparisons,
    })
    manifest = runs[DISPLAY_SEED][0]["manifest"]
    P.class_counts_by_split(raw, manifest, args.fig_dir / "data_class_counts_by_split.png")
    P.windows_by_participant(raw, manifest, args.fig_dir / "data_windows_by_participant.png")
    P.example_windows(raw, args.fig_dir / "data_example_windows.png")
    P.fast_track_figures(rows, details[str(DISPLAY_SEED)], sweeps, communication, DISPLAY_SEED, args.fig_dir)
    print(f"Results: {args.out_dir}\nFigures: {args.fig_dir}")


if __name__ == "__main__":
    main()
