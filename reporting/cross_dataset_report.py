"""Cross-dataset evidence tables. All inputs are saved measurements."""
from pathlib import Path

import numpy as np
import pandas as pd

from .image_snapshot import extract_images, read

SEEDS = [42, 43, 44]
HAR = "UCI HAR"
KEY = ["dataset", "protocol", "method"]
RESOURCE = ["serialized_bytes", "peak_rss_mib", "parameters", "macs",
            "latency_median_ms", "latency_p95_ms", "interleaved_median_ms", "interleaved_p95_ms",
            "upload_mib", "download_mib", "total_mib"]
SNAPSHOT = Path(__file__).with_name("image_runs.csv")


def har_runs(root):
    base = root / "uci_har/results"
    frames = []
    for protocol, filename in [
        ("ladder", "ladder/per_seed.csv"), ("rung_a", "fast_track/test_summary.csv"),
        ("compression", "compression/per_seed.csv"), ("federated", "federated/per_seed.csv")
    ]:
        frame = pd.read_csv(base / filename)
        if protocol == "rung_a":
            frame = frame[frame.method != "rf"].copy()
        if protocol == "compression":
            timing = pd.read_csv(base / "compression/interleaved_latency.csv").rename(columns={
                "latency_median_ms": "interleaved_median_ms", "latency_p95_ms": "interleaved_p95_ms"})
            frame = frame.merge(timing, on=["method", "seed"], how="left", validate="one_to_one")
            if frame.interleaved_median_ms.isna().any():
                raise ValueError("Missing interleaved timing measurements")
        frame.columns = [k.replace("_MB", "_mib").replace("_MiB", "_mib") for k in frame]
        frame = frame.rename(columns={"experiment": "method", "total_params": "parameters",
                                      "estimated_macs": "macs",
                                      "peak_rss_during_inference_mib": "peak_rss_mib"})
        out = frame[["method", "seed"] + [k for k in RESOURCE if k in frame]].copy()
        out["dataset"], out["protocol"] = HAR, protocol
        out["source"] = "uci_har/results/" + filename
        out["accuracy_pct"] = frame.test_accuracy * 100
        out["macro_f1_pct"] = frame.test_macro_f1 * 100
        if protocol == "federated":
            out["rounds"] = read(base / "federated/evaluation_lock.json")["rounds"]
            out["completion_pct"] = frame.completion_rate * 100
            for stat in ("median", "min"):
                out[f"participant_{stat}_pct"] = frame[f"participant_f1_{stat}"] * 100
        else:
            out.loc[out.latency_median_ms.notna(), "threads"] = 1
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def validate(runs):
    if runs.duplicated(KEY + ["seed"]).any():
        raise ValueError("Duplicate dataset/protocol/method/seed")
    for key, group in runs.groupby(KEY):
        if key[1] in ("image_sweep", "ladder", "compression", "rung_a", "federated"):
            if sorted(group.seed.dropna()) != SEEDS or len(group) != 3:
                raise ValueError(f"Missing matched seed in {key}")
    scored = runs[runs.protocol != "ram_profile"]
    if not scored.score_pct.between(0, 100).all():
        raise ValueError("Missing or out-of-range primary score")
    both = runs[runs.upload_mib.notna()]
    # CIFAR reports per-round values to four decimals and totals to two.
    if not np.allclose(both.upload_mib + both.download_mib, both.total_mib, atol=.01, rtol=0):
        raise ValueError("Payload totals disagree with upload plus download")


def comparisons(runs):
    """Pair on seed before aggregation. A single run has no estimated seed SD."""
    rows = []
    def compare(dataset, protocol, method, control, category, control_protocol=None):
        def arm(p, m):
            return runs[(runs.dataset == dataset) & (runs.protocol == p)
                        & (runs.method == m)].set_index("seed").sort_index()
        ref_protocol = control_protocol or protocol
        a, b = arm(protocol, method), arm(ref_protocol, control)
        if a.empty or not a.index.equals(b.index):
            raise ValueError(f"Unmatched comparison: {dataset} {method} vs {control}")
        delta = a.score_pct - b.score_pct
        row = dict(dataset=dataset, category=category, protocol=protocol, method=method,
                   reference_protocol=ref_protocol, reference=control, n_runs=len(a),
                   metric=a.metric.iloc[0], reference_pct=b.score_pct.mean(),
                   score_pct=a.score_pct.mean(), delta_pp=delta.mean(), delta_sd_pp=delta.std())
        for field in ("serialized_bytes", "parameters", "macs", "upload_mib", "total_mib"):
            if b[field].notna().all() and a[field].notna().all():
                row[field + "_saving_pct"] = (100 * (1 - a[field] / b[field])).mean()
        row["rss_change_mib"] = (a.peak_rss_mib - b.peak_rss_mib).mean()
        rows.append(row)

    for dataset in ("MNIST", "CIFAR-10"):
        for p in ("image_sweep", "ram_profile"):
            for m, label in [("dynamic_int8", "classifier"), ("structured_pruning_30pct", "pruning")]:
                compare(dataset, p, m, "baseline", label if p == "image_sweep" else "profile")
    compare("CIFAR-10", "recovery_20", "one_shot", "dense_continuation", "recovery")
    compare(HAR, "ladder", "B", "A", "architecture")
    compare(HAR, "ladder", "C", "B", "recipe")
    compare(HAR, "rung_a", "classifier_int8", "fp32", "classifier")
    compare(HAR, "compression", "classifier_int8", "base", "classifier")
    compare(HAR, "compression", "one_shot", "dense_continuation", "recovery")
    compare("MNIST", "symmetric_estimate", "int8", "fp32", "communication")
    compare("MNIST", "symmetric_estimate", "pruned_int8", "fp32", "combined")
    compare("CIFAR-10", "warm_start", "noniid_a0.5_hetero_int8", "noniid_a0.5_hetero", "communication")
    compare("CIFAR-10", "from_scratch", "u3_noniid_hetero_selection",
            "u3_noniid_hetero_fedavg", "selection")
    compare("CIFAR-10", "from_scratch", "u3_iid_ideal", "centralized", "centralized_gap")
    compare(HAR, "federated", "iid", "natural", "partition")
    compare(HAR, "federated", "int8", "natural", "communication")
    compare(HAR, "federated", "natural", "C", "centralized_gap", "ladder")
    return pd.DataFrame(rows)


def har_details(root, runs):
    folder = root / "uci_har/results/federated"
    lock = read(folder / "evaluation_lock.json")
    rounds, people, partitions = [], [], []
    arms = runs[runs.protocol == "federated"]
    for r in arms.itertuples():
        path = folder / r.method / f"seed{r.seed}"
        history = pd.read_csv(path / "history.csv")
        clients = pd.read_csv(path / "clients.csv")
        scores = read(path / "test_metrics.json")
        if (history["round"].tolist() != list(range(1, lock["rounds"] + 1))
                or len(clients) != lock["clients"]
                or not np.isclose(scores["macro_f1"] * 100, r.score_pct)):
            raise ValueError(f"Inconsistent HAR experiment at {path}")
        for direction in ("upload", "download"):
            recorded = getattr(r, direction + "_mib")
            if not np.isclose(history[direction + "_bytes"].sum() / 2**20, recorded):
                raise ValueError(f"Inconsistent traffic at {path}")
        rounds.append(history.assign(seed=r.seed, method=r.method))
        partitions.append(clients.assign(seed=r.seed, method=r.method))
        for person, value in scores["per_participant_macro_f1"].items():
            people.append(dict(seed=r.seed, method=r.method, participant=int(person),
                               macro_f1_pct=100 * value))
    people = pd.DataFrame(people)
    expected = read(folder.parent / "manifests/manifest_seed42.json")["test_participants"]
    for _, group in people.groupby(["method", "seed"]):
        if sorted(group.participant) != sorted(expected):
            raise ValueError("Unexpected held-out participants")
    partitions = pd.concat(partitions)
    classes = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
    if (partitions.duplicated(["method", "seed", "client"]).any()
            or not partitions[classes].sum(axis=1).eq(partitions.n_windows).all()
            or partitions.groupby(["seed", "method"])[classes].sum().groupby("seed").nunique().gt(1).any().any()):
        raise ValueError("HAR client activity counts disagree")
    return pd.concat(rounds), people, partitions


def cifar_ladder(root):
    stages = []
    for name in ("original_cnn_adam_e5", "improved_cnn_adam_e5_seed42",
                 "adamw_onecycle_e40_seed42", "adamw_onecycle_e40_seed42_random_erasing"):
        path = root / "cifar10/results/snapshots/baselines" / name / "baseline_metrics.json"
        record = read(path)
        stages.append(dict(dataset="CIFAR-10", protocol="historical", method=name,
                           seed=42 if "seed42" in name else None, accuracy_pct=record["test_accuracy"],
                           parameters=record["parameters"], source=path.relative_to(root).as_posix()))
    return pd.DataFrame(stages)


def save(frame, path):
    frame.to_csv(path, index=False, float_format="%.9g", lineterminator="\n")


def report_cross_dataset(root, output, refresh_images=False):
    from .cross_dataset_figures import render
    images = extract_images(root) if refresh_images else pd.read_csv(SNAPSHOT).convert_dtypes()
    runs = pd.concat([images, cifar_ladder(root), har_runs(root)], ignore_index=True)
    runs["metric"] = np.where(runs.dataset == HAR, "macro_f1", "accuracy")
    runs.loc[runs.protocol == "ram_profile", "metric"] = "unscored"
    runs["score_pct"] = runs.macro_f1_pct.where(runs.dataset == HAR, runs.accuracy_pct)
    runs["seed"] = runs.seed.astype("Int64")
    runs = runs.sort_values(KEY + ["seed"]).reset_index(drop=True)
    for col in RESOURCE + ["score_pct", "accuracy_pct", "macro_f1_pct"]:
        runs[col] = runs[col].astype(float)
    validate(runs)
    changes = comparisons(runs)
    history, people, clients = har_details(root, runs)
    grouped = runs.groupby(KEY + ["metric"])
    summary = grouped[["score_pct", "accuracy_pct", *RESOURCE, "completion_pct",
                       "participant_median_pct", "participant_min_pct"]].mean()
    summary.insert(0, "n_runs", grouped.size())
    summary.insert(2, "score_sd_pp", grouped.score_pct.std())
    summary = summary.reset_index()
    tables = output / "tables"
    tables.mkdir(exist_ok=True, parents=True)
    if refresh_images:
        save(images, SNAPSHOT)
    save(runs, tables / "runs.csv")
    save(summary, tables / "summary.csv")
    save(changes, tables / "comparisons.csv")
    save(people, tables / "har_participants.csv")
    render(output / "figures", summary, changes, history, people, clients)
    print(f"Saved {len(runs)} records, {len(summary)} groups and {len(changes)} comparisons in {output}")
