"""Run the CIFAR-10 partition, FedProx, and client-selection experiments."""

import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from torchvision import datasets, transforms

if __package__:
    from .baseline_cifar10 import CNN, CIFAR10CNN, ROOT, cifar10_transform
    from .tuned_checkpoint import TUNED_CHECKPOINT, load_tuned_model
else:
    from baseline_cifar10 import CNN, CIFAR10CNN, ROOT, cifar10_transform
    from tuned_checkpoint import TUNED_CHECKPOINT, load_tuned_model

DATA_DIR = ROOT / "data"
NORM_MEAN, NORM_STD = (0.1307,) * 3, (0.3081,) * 3  # same values as baseline_cifar10.py


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_datasets(model_name="improved"):
    tf = cifar10_transform()
    if model_name == "original":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD)])
    train = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=tf)
    return train, test


@torch.no_grad()
def evaluate(model, loader):
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for x, y in loader:
        out = model(x)
        total_loss += criterion(out, y).item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        seen += x.size(0)
    return total_loss / seen, correct / seen


CLIENT_TIERS = {
    "high": {"ram_mb": 256.0, "threads": 4, "cpu_speed": 1.00, "bandwidth_mbps": 100.0, "dropout": 0.02},
    "mid":  {"ram_mb": 64.0,  "threads": 2, "cpu_speed": 0.60, "bandwidth_mbps": 50.0,  "dropout": 0.05},
    "low":  {"ram_mb": 16.0,  "threads": 1, "cpu_speed": 0.35, "bandwidth_mbps": 20.0,  "dropout": 0.10},
    "tiny": {"ram_mb": 8.0,   "threads": 1, "cpu_speed": 0.20, "bandwidth_mbps": 5.0,   "dropout": 0.15},
}
TIER_MIX = ["high", "high", "mid", "mid", "mid", "low", "low", "low", "tiny", "tiny"]

def partition_iid(labels, n_clients, rng):
    idx = rng.permutation(len(labels))
    return [part.tolist() for part in np.array_split(idx, n_clients)]


def partition_dirichlet(labels, n_clients, alpha, rng, min_size=20):
    labels = np.asarray(labels)
    n_classes = int(labels.max()) + 1
    for attempt in range(1000):
        if attempt == 500:  # very skewed split on a small dataset: relax the minimum
            min_size = max(1, min_size // 4)
        parts = [[] for _ in range(n_clients)]
        for c in range(n_classes):
            idx_c = rng.permutation(np.where(labels == c)[0])
            props = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx_c, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [rng.permutation(p).tolist() for p in parts]
    raise RuntimeError("Could not create a Dirichlet split; try a larger alpha or more data")


def label_counts(labels, parts):
    labels = np.asarray(labels)
    return np.stack([np.bincount(labels[p], minlength=10) for p in parts])


# Memory / communication estimates
def activation_bytes_per_image(model):
    """Bytes of layer outputs for one image (forward pass)."""
    total = []
    hooks = [m.register_forward_hook(lambda mod, i, o: total.append(o.numel() * 4))
             for m in model.modules() if len(list(m.children())) == 0]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    for h in hooks:
        h.remove()
    return sum(total)


def training_memory_mb(param_bytes, act_bytes, batch_size):
    """Estimated peak memory for local SGD training:
    weights + gradients + momentum (3x params) + activations kept for backward and their
    gradients (2x activations) + the input batch."""
    input_bytes = batch_size * 3 * 32 * 32 * 4
    return (3 * param_bytes + 2 * act_bytes * batch_size + input_bytes) / (1024 * 1024)


def state_bytes(state, compress):
    """Bytes needed to send a model state / update."""
    total = 0
    for v in state.values():
        if v.is_floating_point():
            total += v.numel() * (1 if compress == "int8" else 4) + (4 if compress == "int8" else 0)
        else:
            total += v.numel() * v.element_size()
    return total


def int8_roundtrip(t):
    """Symmetric per-tensor INT8 quantize -> dequantize (what the server receives)."""
    scale = t.abs().max() / 127.0
    if scale == 0:
        return t.clone()
    return torch.clamp(torch.round(t / scale), -127, 127) * scale
# Client training and aggregation
def build_model(name, checkpoint=None, *, from_scratch=False):
    if name == "improved":
        if from_scratch:
            return CIFAR10CNN().to(memory_format=torch.channels_last)
        return load_tuned_model(Path(checkpoint) if checkpoint else TUNED_CHECKPOINT)
    return CNN()


def local_train(global_model, dataset, indices, batch_size, epochs, lr, threads, *, mu, skip_singletons):
    torch.set_num_threads(threads)
    model = copy.deepcopy(global_model)
    model.train()
    global_params = [p.detach().clone() for p in global_model.parameters()] if mu > 0 else []
    has_batch_norm = skip_singletons and any(isinstance(layer, nn.BatchNorm2d) for layer in model.modules())
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=True)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    start = time.perf_counter()
    for _ in range(epochs):
        for x, y in loader:
            if has_batch_norm and x.size(0) < 2:
                continue  # BatchNorm cannot train on a batch of 1
            opt.zero_grad()
            loss = criterion(model(x), y)
            if mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + (mu / 2) * prox
            loss.backward()
            opt.step()
    return model.state_dict(), time.perf_counter() - start


def fedavg(global_state, client_states, weights, compress):
    new_state = copy.deepcopy(global_state)
    total = float(sum(weights))
    for key, g in global_state.items():
        if not g.is_floating_point():
            new_state[key] = client_states[0][key].clone()
            continue
        avg_delta = torch.zeros_like(g)
        for s, w in zip(client_states, weights):
            delta = s[key] - g
            if compress == "int8":
                delta = int8_roundtrip(delta)
            avg_delta += delta * (w / total)
        new_state[key] = g + avg_delta
    return new_state


# Use descriptive CLI names while keeping the experiment tags in existing reports.
PARTITION_PRESETS = {
    "iid_fedavg": ("iid_ideal", "iid", None, False, "none"),
    "non_iid_fedavg": ("noniid_a0.5_ideal", "dirichlet", 0.5, False, "none"),
    "non_iid_fedavg_alpha_01": ("noniid_a0.1_ideal", "dirichlet", 0.1, False, "none"),
    "iid_heterogeneous_fedavg": ("iid_hetero", "iid", None, True, "none"),
    "non_iid_heterogeneous_fedavg": ("noniid_a0.5_hetero", "dirichlet", 0.5, True, "none"),
    "non_iid_heterogeneous_int8": ("noniid_a0.5_hetero_int8", "dirichlet", 0.5, True, "int8"),
}

SELECTION_PRESETS = {
    "iid_fedavg": ("u3_iid_ideal", "iid", False, False, False),
    "non_iid_fedavg": ("u3_noniid_ideal", "dirichlet", False, False, False),
    "non_iid_heterogeneous_fedavg": ("u3_noniid_hetero_fedavg", "dirichlet", True, False, False),
    "fedprox": ("u3_noniid_hetero_fedprox", "dirichlet", True, True, False),
    "hardware_selection": ("u3_noniid_hetero_selection", "dirichlet", True, False, True),
    "fedprox_hardware_selection": ("u3_noniid_hetero_both", "dirichlet", True, True, True),
}


def client_profiles(clients, hetero, max_threads):
    tiers = [TIER_MIX[i % len(TIER_MIX)] for i in range(clients)] if hetero else ["ideal"] * clients
    ideal = {
        "ram_mb": float("inf"), "threads": max_threads, "cpu_speed": 1.0,
        "bandwidth_mbps": float("inf"), "dropout": 0.0,
    }
    profiles = []
    for tier in tiers:
        profile = dict(ideal if tier == "ideal" else CLIENT_TIERS[tier])
        profile["threads"] = min(profile["threads"], max_threads)
        profiles.append(profile)
    return tiers, profiles


def communication_seconds(upload_bytes, download_bytes, profile):
    return (upload_bytes + download_bytes) * 8 / (profile["bandwidth_mbps"] * 1e6)


def run_experiment(cfg, args, train_set, test_loader, labels, output_dir, *, selection_suite):
    tag = cfg["tag"]
    print(f"\n=== Experiment: {tag} ===")
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if cfg["partition"] == "iid":
        parts = partition_iid(labels, args.clients, rng)
    else:
        parts = partition_dirichlet(labels, args.clients, cfg["alpha"], rng)
    counts = label_counts(labels, parts)
    pd.DataFrame(counts, columns=[f"class_{c}" for c in range(10)]).assign(
        client=range(args.clients),
    ).to_csv(output_dir / f"federated_{tag}_label_counts.csv", index=False)

    max_threads = max(1, os.cpu_count() or 1)
    tiers, profiles = client_profiles(args.clients, cfg["hetero"], max_threads)
    global_model = build_model(args.model, args.checkpoint, from_scratch=args.from_scratch)
    _, initial_accuracy = evaluate(global_model, test_loader)
    print(f"  Initial model accuracy: {initial_accuracy:.4f}")
    param_bytes = sum(p.numel() * 4 for p in global_model.parameters())
    act_bytes = activation_bytes_per_image(global_model)
    initial_state = global_model.state_dict()
    download = state_bytes(initial_state, "none")
    planned_upload = state_bytes(initial_state, cfg["compress"])

    sec_per_sample = {}
    round_rows, client_rows = [], []
    cumulative_mb = 0.0
    minimum_batch = 2 if selection_suite else 1
    for rnd in range(1, args.rounds + 1):
        global_state = copy.deepcopy(global_model.state_dict())
        work = [1.0] * args.clients
        if cfg["selection"] and cfg["hetero"] and sec_per_sample:
            comm = [communication_seconds(planned_upload, download, prof) for prof in profiles]
            fastest = min(sec_per_sample[c] * len(parts[c]) + comm[c] for c in sec_per_sample)
            planned_deadline = args.deadline_factor * fastest * args.safety
            for c, seconds in sec_per_sample.items():
                work[c] = float(np.clip((planned_deadline - comm[c]) / (seconds * len(parts[c])), 0.0, 1.0))

        results, round_clients = [], []
        for c, prof in enumerate(profiles):
            indices = parts[c]
            row = {"round": rnd, "client": c, "tier": tiers[c], "samples": len(indices)}
            if selection_suite:
                row["work_fraction"] = round(work[c], 3)
            bs = args.batch_size
            mem = training_memory_mb(param_bytes, act_bytes, bs)
            if args.ram_policy == "adapt":
                while mem > prof["ram_mb"] and bs > minimum_batch:
                    bs //= 2
                    mem = training_memory_mb(param_bytes, act_bytes, bs)
            row.update(batch_size=bs, est_train_mem_mb=round(mem, 2), ram_mb=prof["ram_mb"])
            round_clients.append(row)

            if mem > prof["ram_mb"]:
                row["status"] = "dropped_ram"
            elif selection_suite and work[c] < args.min_work:
                row["status"] = "skipped_selection"
            elif rng.random() < prof["dropout"]:
                row["status"] = "dropped_offline"
            else:
                n_use = max(2, int(round(work[c] * len(indices))))
                if n_use < len(indices):
                    indices = rng.choice(indices, n_use, replace=False).tolist()
                state, wall = local_train(
                    global_model, train_set, indices, bs, args.local_epochs, args.lr, prof["threads"],
                    mu=cfg["mu"], skip_singletons=selection_suite,
                )
                upload = planned_upload if selection_suite else state_bytes(state, cfg["compress"])
                compute_s = wall / prof["cpu_speed"]
                sec_per_sample[c] = compute_s / len(indices)
                comm_s = communication_seconds(upload, download, prof)
                elapsed = compute_s + comm_s
                row["status"] = "ok"
                if selection_suite:
                    row["samples_used"] = len(indices)
                row.update(sim_time_s=round(elapsed, 3), compute_s=round(compute_s, 3), comm_s=round(comm_s, 3))
                if not selection_suite:
                    row["upload_mb"] = upload / 1024 ** 2
                results.append((c, state, len(indices), elapsed, upload))
                continue
            if not selection_suite:
                row["sim_time_s"] = None

        used = results
        deadline = None
        if results and cfg["hetero"] and args.deadline_factor > 0:
            deadline = args.deadline_factor * min(result[3] for result in results)
            used = []
            for result in results:
                if result[3] <= deadline:
                    used.append(result)
                else:
                    round_clients[result[0]]["status"] = "dropped_deadline"
        if used:
            global_model.load_state_dict(fedavg(
                global_state, [result[1] for result in used], [result[2] for result in used], cfg["compress"],
            ))

        torch.set_num_threads(max_threads)
        loss, accuracy = evaluate(global_model, test_loader)
        # The partition experiments count a download for every client. The
        # selection experiments exclude clients ruled out before transmission.
        downloads = args.clients
        if selection_suite:
            downloads = sum(row["status"] not in ("skipped_selection", "dropped_ram") for row in round_clients)
        client_rows.extend(round_clients)
        upload_mb = sum(result[4] for result in results) / 1024 ** 2
        down_mb = downloads * download / 1024 ** 2
        cumulative_mb += upload_mb + down_mb
        round_time = deadline if len(used) < len(results) else max((result[3] for result in used), default=0.0)
        round_rows.append({
            "experiment": tag, "round": rnd, "test_accuracy": round(accuracy, 4),
            "test_loss": round(loss, 4), "round_time_s": round(round_time, 2),
            "clients_completed": len(used), "clients_total": args.clients,
            "completion_rate": round(len(used) / args.clients, 3),
            "upload_mb": round(upload_mb, 4), "download_mb": round(down_mb, 4),
            "cumulative_comm_mb": round(cumulative_mb, 4),
        })
        print(f"  round {rnd:>2}/{args.rounds}  acc={accuracy:.4f}  completed={len(used)}/"
              f"{args.clients}  round_time={round_time:.1f}s  comm={cumulative_mb:.1f}MB")

    rounds = pd.DataFrame(round_rows)
    clients = pd.DataFrame(client_rows)
    rounds.to_csv(output_dir / f"federated_{tag}_rounds.csv", index=False)
    clients.to_csv(output_dir / f"federated_{tag}_clients.csv", index=False)
    return summarize(cfg, args, rounds, clients, initial_accuracy, cumulative_mb, selection_suite)


def summarize(cfg, args, rounds, clients, initial_accuracy, cumulative_mb, selection_suite):
    partition = cfg["partition"] if cfg["alpha"] is None else f"dirichlet(alpha={cfg['alpha']})"
    status = clients["status"]
    accuracy = {
        "initial_test_accuracy": initial_accuracy,
        "final_accuracy": rounds["test_accuracy"].iloc[-1],
        "best_accuracy": rounds["test_accuracy"].max(),
    }
    outcomes = {
        "mean_completion_rate": round(rounds["completion_rate"].mean(), 3),
        "total_comm_mb": round(cumulative_mb, 2),
    }
    drops = {name: int((status == name).sum()) for name in ("dropped_ram", "dropped_offline", "dropped_deadline")}
    memory = {"max_est_train_mem_mb": round(clients["est_train_mem_mb"].max(), 2)}
    if selection_suite:
        ok = clients[status == "ok"]
        return {
            "experiment": cfg["tag"], "model": args.model, "partition": partition,
            "heterogeneous": cfg["hetero"], "fedprox_mu": cfg["mu"], "client_selection": cfg["selection"],
            **accuracy,
            "mean_last3_accuracy": round(rounds["test_accuracy"].tail(3).mean(), 4),
            "mean_round_time_s": round(rounds["round_time_s"].mean(), 2),
            **outcomes,
            "mean_work_fraction": round(ok["work_fraction"].mean(), 3) if len(ok) else None,
            **drops,
            "skipped_selection": int((status == "skipped_selection").sum()),
            **memory,
        }
    reached = rounds.loc[rounds["test_accuracy"] >= args.target_acc, "round"]
    rounds_to_target = int(reached.iloc[0]) if len(reached) else None
    if initial_accuracy >= args.target_acc:
        rounds_to_target = 0
    return {
        "experiment": cfg["tag"], "partition": partition,
        "heterogeneous": cfg["hetero"], "compression": cfg["compress"],
        **accuracy,
        f"rounds_to_{int(args.target_acc * 100)}pct": rounds_to_target,
        "mean_round_time_s": round(rounds["round_time_s"].mean(), 2),
        "total_time_s": round(rounds["round_time_s"].sum(), 1),
        **outcomes, **drops, **memory,
    }


def add_shared_options(parser, *, rounds, data_fraction):
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--compress", choices=("none", "int8"), default="none")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=rounds)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.003, help="Local SGD learning rate (default: %(default)s).")
    parser.add_argument("--deadline-factor", type=float, default=4.0)
    parser.add_argument("--data-fraction", type=float, default=data_fraction)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", help="Directory for this run's metrics.")
    parser.add_argument("--quick", action="store_true", help="Use two rounds and a small dataset subset.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    suites = parser.add_subparsers(dest="suite", required=True)
    partitions = suites.add_parser("partitions", help="Compare IID, non-IID, heterogeneous, and INT8 FedAvg.")
    add_shared_options(partitions, rounds=20, data_fraction=1.0)
    partitions.add_argument("--preset", choices=("all", "none", *PARTITION_PRESETS), default="none")
    partitions.add_argument("--tag", default="custom")
    partitions.add_argument("--partition", choices=("iid", "dirichlet"), default="dirichlet")
    partitions.add_argument("--hetero", action="store_true")
    partitions.add_argument("--ram-policy", choices=("adapt", "drop"), default="adapt")
    partitions.add_argument("--target-acc", type=float, default=0.45)
    partitions.add_argument("--checkpoint", default=str(TUNED_CHECKPOINT))
    partitions.set_defaults(model="improved", from_scratch=False, min_work=0.0)

    selection = suites.add_parser("client-selection", help="Compare FedAvg, FedProx, and hardware-aware selection.")
    add_shared_options(selection, rounds=10, data_fraction=0.1)
    selection.add_argument("--model", choices=("improved", "original"), default="improved")
    start = selection.add_mutually_exclusive_group()
    start.add_argument("--checkpoint", help="Override the tuned improved-model checkpoint.")
    start.add_argument("--from-scratch", action="store_true", help="Initialize from the run seed.")
    legacy_tags = [preset[0] for preset in SELECTION_PRESETS.values()]
    selection.add_argument("--only", "--preset", nargs="+", choices=(*SELECTION_PRESETS, *legacy_tags),
                           help="Choose named presets. Omit to run all six.")
    selection.add_argument("--mu", type=float, default=0.01, help="FedProx strength.")
    selection.add_argument("--safety", type=float, default=0.8, help="Fraction of deadline available for selection.")
    selection.add_argument("--min-work", type=float, default=0.1)
    selection.set_defaults(ram_policy="adapt")

    args = parser.parse_args(argv)
    if args.model == "original" and args.checkpoint:
        selection.error("--checkpoint is for the improved model")
    if args.model == "improved" and not args.from_scratch and args.checkpoint is None:
        args.checkpoint = str(TUNED_CHECKPOINT)
    if min(args.clients, args.rounds, args.batch_size) < 1 or not 0 < args.data_fraction <= 1:
        parser.error("Clients, rounds, and batch size must be positive. Data fraction must be in (0, 1].")
    return args


def experiment_configs(args):
    if args.suite == "client-selection":
        configs = []
        for name, (tag, partition, hetero, fedprox, selection) in SELECTION_PRESETS.items():
            if not args.only or name in args.only or tag in args.only:
                configs.append(dict(tag=tag, partition=partition, alpha=None if partition == "iid" else args.alpha,
                                    hetero=hetero, compress=args.compress, mu=args.mu if fedprox else 0.0,
                                    selection=selection))
        return configs
    if args.preset == "none":
        presets = [(args.tag, args.partition, None if args.partition == "iid" else args.alpha,
                    args.hetero, args.compress)]
    elif args.preset == "all":
        presets = PARTITION_PRESETS.values()
    else:
        presets = [PARTITION_PRESETS[args.preset]]
    return [
        dict(tag=tag, partition=partition, alpha=alpha, hetero=hetero, compress=compress, mu=0.0, selection=False)
        for tag, partition, alpha, hetero, compress in presets
    ]


def main(argv=None):
    args = parse_args(argv)
    selection_suite = args.suite == "client-selection"
    output = Path(args.output_dir).resolve() if args.output_dir else ROOT / "results" / "federated"
    output.mkdir(parents=True, exist_ok=True)
    if args.quick:
        args.rounds, args.data_fraction = 2, 0.04
    train_set, test_set = get_datasets(args.model)
    labels = np.array(train_set.targets)
    if args.data_fraction < 1:
        rng = np.random.default_rng(args.seed)
        keep = np.sort(rng.choice(len(labels), int(len(labels) * args.data_fraction), replace=False))
        train_set = Subset(train_set, keep.tolist())
        labels = labels[keep]
    if args.quick:
        test_set = Subset(test_set, range(1000))
    test_loader = DataLoader(test_set, batch_size=500, shuffle=False)

    configs = experiment_configs(args)
    rows = [
        run_experiment(cfg, args, train_set, test_loader, labels, output, selection_suite=selection_suite)
        for cfg in configs
    ]
    report = pd.DataFrame(rows)
    name = "client_selection" if selection_suite else "partition"
    summary_path = output / f"{name}_summary.csv"
    if not selection_suite and args.preset != "all":
        legacy_dir = output if args.output_dir else output.parent
        for existing in (summary_path, legacy_dir / "federated_update2_summary.csv"):
            if existing.is_file():
                old = pd.read_csv(existing)
                report = pd.concat([old[~old["experiment"].isin(report["experiment"])], report], ignore_index=True)
                break
    report.to_csv(summary_path, index=False)
    internal = {"suite", "ram_policy"} if selection_suite else {"suite", "model", "from_scratch", "min_work"}
    settings = {key: value for key, value in vars(args).items() if key not in internal}
    if selection_suite and settings["only"]:
        settings["only"] = [cfg["tag"] for cfg in configs]
    (output / f"{name}_settings.json").write_text(json.dumps(
        {"args": settings, "tiers": CLIENT_TIERS, "tier_mix": TIER_MIX}, indent=2,
    ), encoding="utf-8")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
