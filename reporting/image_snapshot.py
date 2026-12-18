"""Extract compact, portable evidence from the Git-ignored image experiments."""
import json
from pathlib import Path

import pandas as pd


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract_images(root):
    follow = root / "results/followup"
    rows = []
    ram = read(follow / "inference_ram.json")["models"]
    for key, dataset, baseline in [("mnist", "MNIST", "baseline_model.pt"),
                                   ("cifar10", "CIFAR-10", "baseline_tuned_model.pt")]:
        methods = {"baseline": baseline, "dynamic_int8": "quantized_model.pt",
                   "structured_pruning_30pct": "pruned_structured_p30.pt"}
        for seed in (42, 43, 44):
            folder = follow / "seeds" / key / f"seed_{seed}"
            trial = read(folder / "results/compression_trial.json")
            if trial["seed"] != seed:
                raise ValueError(f"Unexpected seed in {folder}")
            for method, filename in methods.items():
                rows.append(dict(dataset=dataset, protocol="image_sweep", seed=seed,
                                 method=method, accuracy_pct=trial[method],
                                 serialized_bytes=(folder / "models" / filename).stat().st_size,
                                 source=folder.relative_to(root).as_posix()))
        for method, filename in methods.items():
            # Host profiling used separate checkpoints without seed identifiers.
            record, = [r for r in ram if r["dataset"] == key
                       and Path(r["checkpoint"].replace(chr(92), "/")).name == filename]
            rows.append(dict(dataset=dataset, protocol="ram_profile", method=method,
                             serialized_bytes=record["checkpoint_bytes"],
                             peak_rss_mib=record["peak_rss_during_inference_mib"],
                             source="results/followup/inference_ram.json#" + filename))

    path = root / "mnist/results/federated/communication_by_round.csv"
    last = pd.read_csv(path).iloc[-1]
    if last["round"] != 10:
        raise ValueError("Incomplete MNIST simulation")
    for tag, name in [("f32", "fp32"), ("i8", "int8"), ("combined", "pruned_int8")]:
        rows.append(dict(dataset="MNIST", protocol="symmetric_estimate", method=name,
                         rounds=10, accuracy_pct=last[f"accuracy_{tag}"],
                         total_mib=last[f"cumulative_cost_{tag}"], source=path.relative_to(root).as_posix()))

    for folder, protocol, summary, count in [
            (root / "cifar10/results/federated", "warm_start", "partition_summary.csv", 10),
            (follow / "federated_s42_r30", "from_scratch", "centralised_comparison.csv", 30)]:
        settings = "partition_settings.json" if count == 10 else "client_selection_settings.json"
        args = read(folder / settings)["args"]
        for r in pd.read_csv(folder / summary).itertuples():
            path = folder / f"federated_{r.experiment}_rounds.csv"
            history = pd.read_csv(path)
            if history["round"].tolist() != list(range(1, count + 1)) or args["rounds"] != count:
                raise ValueError(f"Invalid round history in {path}")
            if abs(history.iloc[-1]["test_accuracy"] - r.final_accuracy) > .0001:
                raise ValueError(f"Final accuracy mismatch in {path}")
            rows.append(dict(dataset="CIFAR-10", protocol=protocol, seed=args["seed"],
                             method=r.experiment, rounds=count, accuracy_pct=100 * r.final_accuracy,
                             upload_mib=history.upload_mb.sum(), download_mib=history.download_mb.sum(),
                             total_mib=r.total_comm_mb, completion_pct=100 * r.mean_completion_rate,
                             source=path.relative_to(root).as_posix()))
        if count == 30:
            rows.append(dict(dataset="CIFAR-10", protocol=protocol, seed=args["seed"],
                             method="centralized", accuracy_pct=r.centralised_test_accuracy_percent,
                             source=(folder / summary).relative_to(root).as_posix()))

    path = root / "cifar10/results/pruning/baseline_tuned_model_s42_e20/report.json"
    report = read(path)
    target, = [item for item in report["structured"] if item["target"] == .25]
    for method, result, artifact in [
            ("dense_continuation", report["dense_control"], report["dense_control"]),
            (target["winner"], target, target["variants"][target["winner"]])]:
        architecture = report["baseline"] if method == "dense_continuation" else target["selected"]
        rows.append(dict(dataset="CIFAR-10", protocol="recovery_20", seed=report["seed"],
                         method=method, accuracy_pct=result["test_accuracy"],
                         serialized_bytes=artifact["artifact"]["bytes"],
                         parameters=architecture["parameters"], macs=architecture["conv_linear_macs"],
                         latency_median_ms=result["latency"]["median_ms"],
                         latency_p95_ms=result["latency"]["p95_ms"],
                         threads=result["latency"]["threads"], source=path.relative_to(root).as_posix()))
    return pd.DataFrame(rows).convert_dtypes()
