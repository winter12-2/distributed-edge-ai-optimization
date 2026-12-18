# step 6 - federated learning on uci har
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import shutil
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import har_config as C
from har_data import assert_disjoint, load_raw, load_split
from har_metrics import evaluate, load_predictions, participant_bootstrap, save_json, save_predictions
from har_model import WideCNN, param_report

FED_DIR = C.DEFAULT_OUT_DIR / "federated"
FIG_DIR = C.DEFAULT_FIG_DIR / "federated"
EXPERIMENTS = ["natural", "iid", "int8"]


# step 6.1 clients
def natural_partition(subjects: np.ndarray, train_ids: list) -> list:
    # one client per train person
    return [np.flatnonzero(subjects == s) for s in sorted(train_ids)]


def iid_partition(n_windows: int, n_clients: int, seed: int) -> list:
    # shuffle all train windows into n_clients about equal clients
    idx = np.random.default_rng(seed).permutation(n_windows)
    return [np.sort(part) for part in np.array_split(idx, n_clients)]


def check_partition(parts: list, n_windows: int) -> None:
    # every train window has to be in exactly one client
    if not parts or any(len(idx) == 0 for idx in parts):
        raise ValueError("Each client needs at least one window")
    if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(n_windows)):
        raise ValueError("Each training window must occur exactly once")


def client_table(parts: list, y: np.ndarray, subjects: np.ndarray) -> list:
    # window count + activity counts per client, saved to clients.csv
    rows = []
    for k, idx in enumerate(parts):
        counts = np.bincount(y[idx], minlength=C.N_CLASSES)
        rows.append({"client": k,
                     "participants": " ".join(str(s) for s in sorted(set(subjects[idx].tolist()))),
                     "n_windows": int(len(idx)),
                     **{name: int(c) for name, c in zip(C.CLASS_NAMES, counts)}})
    return rows


# step 6.2 fedavg + int8 uploads
def int8_roundtrip(t: torch.Tensor) -> torch.Tensor:
    # symmetric per-tensor int8, quantize then dequantize (what the server gets)
    scale = t.abs().max() / 127.0
    if scale == 0:
        return t.clone()
    return torch.clamp(torch.round(t / scale), -127, 127) * scale


def payload_bytes(state: dict, int8: bool) -> int:
    # bytes to send one model/update, batchnorm buffers included
    # int8 = 1 byte per value + a 4 byte scale per tensor
    total = 0
    for v in state.values():
        if v.is_floating_point():
            total += v.numel() * (1 if int8 else 4) + (4 if int8 else 0)
        else:
            total += v.numel() * v.element_size()
    return total


def fedavg(global_state: dict, client_states: list, weights: list, int8: bool) -> dict:
    # sample weighted average of the client deltas
    # batchnorm policy: running mean/var get averaged the same way as the weights,
    # num_batches_tracked just takes the max
    if len(client_states) != len(weights) or not weights or any(w <= 0 for w in weights):
        raise ValueError("Each contributing client needs a positive sample count")
    total = float(sum(weights))
    new = {}
    for key, g in global_state.items():
        if not g.is_floating_point():
            new[key] = torch.stack([s[key] for s in client_states]).max()
            continue
        acc = torch.zeros_like(g)
        for s, w in zip(client_states, weights):
            delta = s[key] - g
            if int8:
                delta = int8_roundtrip(delta)
            acc += delta * (w / total)
        new[key] = g + acc
    return new


def local_train(global_model: nn.Module, X: torch.Tensor, y: torch.Tensor, args,
                gen: torch.Generator) -> dict:
    # one client trains a copy of the global model with sgd
    model = copy.deepcopy(global_model)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(args.local_epochs):
        order = torch.randperm(len(y), generator=gen)
        for start in range(0, len(y), args.batch_size):
            b = order[start:start + args.batch_size]
            opt.zero_grad()
            loss_fn(model(X[b]), y[b]).backward()
            opt.step()
    return model.state_dict()


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor) -> tuple:
    model.eval()
    logits = torch.cat([model(X[i:i + 1024]) for i in range(0, len(X), 1024)])
    prob = torch.softmax(logits, dim=1)
    return prob.argmax(1).numpy(), prob.numpy()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_digest(split):
    # Bind the actual normalized inputs and row order, even if the raw cache changes.
    h = hashlib.sha256()
    for group in ("train", "val", "test"):
        for key in ("X", "y", "subject"):
            a = np.ascontiguousarray(split[group][key])
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a)
    return h.hexdigest()


def settings(experiment, seed, args, split):
    manifest = split["manifest"]
    assert_disjoint(manifest)
    if (set(split["train"]["subject"].tolist()) != set(manifest["train_participants"])
            or len(manifest["train_participants"]) != args.clients):
        raise ValueError("Client count or participant IDs differ from manifest")
    return dict(experiment=experiment, seed=seed, lr=args.lr, rounds=args.rounds,
                clients=args.clients, local_epochs=args.local_epochs, batch_size=args.batch_size,
                momentum=0.9, weight_decay=args.weight_decay,
                manifest_sha256=manifest["manifest_sha256"], data_sha256=split_digest(split),
                torch_version=str(torch.__version__), numpy_version=np.__version__,
                threads=torch.get_num_threads(), model="WideCNN (Rung B/C architecture)",
                upload="INT8 deltas, per-tensor symmetric" if experiment == "int8" else "FP32",
                download="FP32", aggregation="sample-weighted FedAvg",
                batchnorm_policy="running stats sample-weighted, num_batches_tracked = max",
                initialization="from scratch (torch.manual_seed(seed))",
                participation="All clients train and return one update every round")


TRAIN_FILES = ("model.pt", "history.csv", "clients.csv", "val_metrics.json")


def verified_run(folder, expected):
    if not (folder / "config.json").is_file():
        raise ValueError(f"Incomplete run at {folder}. Restore it or use a fresh --out-dir")
    cfg = read_json(folder / "config.json")
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Training settings mismatch at {folder}")
    if set(cfg.get("sha256", {})) != set(TRAIN_FILES):
        raise ValueError(f"Missing training hashes at {folder}")
    for name in TRAIN_FILES:
        path = folder / name
        if not path.is_file() or digest(path) != cfg["sha256"][name]:
            raise ValueError(f"Missing or changed training artifact: {path}")
    return cfg


def run(experiment, seed, args, split, out_dir):
    """Train through validation only. Official inference belongs to the locked phase."""
    cfg = settings(experiment, seed, args, split)
    tr, va = split["train"], split["val"]
    if experiment == "iid":
        parts = iid_partition(len(tr["y"]), args.clients, seed)
    else:
        parts = natural_partition(tr["subject"], split["manifest"]["train_participants"])
    check_partition(parts, len(tr["y"]))
    int8 = experiment == "int8"

    out_dir.mkdir(parents=True, exist_ok=True)
    clients = client_table(parts, tr["y"], tr["subject"])
    with open(out_dir / "clients.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(clients[0]))
        w.writeheader()
        w.writerows(clients)

    torch.manual_seed(seed)
    model = WideCNN()
    Xtr, ytr = torch.from_numpy(tr["X"]), torch.from_numpy(tr["y"])
    Xva = torch.from_numpy(va["X"])
    gen = torch.Generator().manual_seed(seed)

    down_b = payload_bytes(model.state_dict(), int8=False)
    up_b = payload_bytes(model.state_dict(), int8=int8)
    history, cum_up, cum_down = [], 0, 0
    for rnd in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        g_state = copy.deepcopy(model.state_dict())
        states, weights = [], []
        for idx in parts:
            i = torch.from_numpy(idx)
            states.append(local_train(model, Xtr[i], ytr[i], args, gen))
            weights.append(len(idx))
        model.load_state_dict(fedavg(g_state, states, weights, int8))
        round_s = time.perf_counter() - t0

        # Full participation is a simulation assumption. Failed training aborts the round.
        cum_up += up_b * len(parts)
        cum_down += down_b * len(parts)
        pred, _ = predict(model, Xva)
        m = evaluate(va["y"], pred, va["subject"])
        history.append({"round": rnd, "clients_completed": len(states), "val_macro_f1": round(m["macro_f1"], 5),
                        "val_accuracy": round(m["accuracy"], 5),
                        "upload_bytes": up_b * len(parts), "download_bytes": down_b * len(parts),
                        "cum_upload_bytes": cum_up, "cum_download_bytes": cum_down,
                        "round_time_s": round(round_s, 3)})
        print(f"  [{experiment} seed {seed} lr {args.lr}] round {rnd:>2}/{args.rounds}  "
              f"val macro-F1={m['macro_f1']:.4f}  ({round_s:.1f}s)")

    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    torch.save(model.state_dict(), out_dir / "model.pt")
    save_json(out_dir / "val_metrics.json", m)

    cfg.update(params=param_report(model), upload_bytes_per_client_round=up_b,
               download_bytes_per_client_round=down_b,
               sha256={name: digest(out_dir / name) for name in TRAIN_FILES})
    save_json(out_dir / "config.json", cfg)


def training_row(folder, cfg):
    with (folder / "history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    if [int(h["round"]) for h in history] != list(range(1, cfg["rounds"] + 1)):
        raise ValueError(f"Incomplete history at {folder}")
    for direction in ("upload", "download"):
        per_round = cfg[f"{direction}_bytes_per_client_round"] * cfg["clients"]
        for i, h in enumerate(history, 1):
            if (int(h[f"{direction}_bytes"]) != per_round
                    or int(h[f"cum_{direction}_bytes"]) != per_round * i):
                raise ValueError(f"Invalid {direction} accounting at {folder}")
    up = int(history[-1]["cum_upload_bytes"])
    down = int(history[-1]["cum_download_bytes"])
    completed = sum(int(h.get("clients_completed", cfg["clients"])) for h in history)
    return dict(experiment=cfg["experiment"], seed=cfg["seed"], lr=cfg["lr"],
                val_macro_f1=read_json(folder / "val_metrics.json")["macro_f1"],
                upload_MiB=up / 2**20, download_MiB=down / 2**20, total_MiB=(up + down) / 2**20,
                mean_round_time_s=float(np.mean([float(h["round_time_s"]) for h in history])),
                completion_rate=completed / (cfg["clients"] * cfg["rounds"]),
                manifest_sha256=cfg["manifest_sha256"])


def test_eval(folder, te, checkpoint_hash, *, legacy=False):
    predictions = folder / "test_predictions.csv"
    metrics = folder / "test_metrics.json"
    if predictions.exists() or metrics.exists() or legacy:
        if not predictions.is_file() or not metrics.is_file():
            raise ValueError(f"Incomplete prediction cache at {folder}")
        saved = read_json(metrics)
        if not legacy and (saved.get("checkpoint_sha256") != checkpoint_hash
                           or saved.get("predictions_sha256") != digest(predictions)):
            raise ValueError(f"Prediction cache mismatch at {folder}")
        cached = load_predictions(predictions)
        if any(not np.array_equal(cached[k], te[v]) for k, v in
               (("y_true", "y"), ("subject", "subject"))):
            raise ValueError(f"Test split mismatch at {folder}")
        pred = cached["y_pred"]
    else:
        saved = None
        model = WideCNN()
        model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        pred, prob = predict(model, torch.from_numpy(te["X"]))
        pending = predictions.with_suffix(".tmp")
        save_predictions(pending, te["y"], pred, te["subject"], prob)
        pending.replace(predictions)
    m = evaluate(te["y"], pred, te["subject"])
    m["bootstrap"] = participant_bootstrap(te["y"], pred, te["subject"])
    if saved is None:
        save_json(metrics, dict(m, checkpoint_sha256=checkpoint_hash,
                                predictions_sha256=digest(predictions)))
    elif any(saved.get(k) != v for k, v in m.items()):
        raise ValueError(f"Saved metrics disagree with predictions at {folder}")
    return {"test_macro_f1": m["macro_f1"], "test_accuracy": m["accuracy"],
            "test_ci95_low": m["bootstrap"]["ci95_low"], "test_ci95_high": m["bootstrap"]["ci95_high"],
            "participant_f1_median": m["participant_macro_f1_median"],
            "participant_f1_min": m["participant_macro_f1_min"]}


def write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def lr_tag(lr: float) -> str:
    return f"lr{lr:g}"


# phases
def search_folder(lr, seed):
    return FED_DIR / "lr_search" / lr_tag(lr) / f"seed{seed}"


def phase_lr(args, raw):
    if (FED_DIR / "evaluation_lock.json").exists() or (FED_DIR / "lr_selection.json").exists():
        raise ValueError("Search already recorded. Use --phase final or a fresh --out-dir")
    rows, hashes = [], {}
    for lr in args.lrs:
        args.lr = lr
        for seed in args.seeds:
            split = load_split(seed, raw=raw)
            out = search_folder(lr, seed)
            if not out.exists():
                run("natural", seed, args, split, out)
            cfg = verified_run(out, settings("natural", seed, args, split))
            hashes[f"{lr_tag(lr)}/{seed}"] = digest(out / "config.json")
            rows.append(training_row(out, cfg))
    write_csv(FED_DIR / "lr_search" / "per_seed.csv", rows)
    means = {lr: float(np.mean([r["val_macro_f1"] for r in rows if r["lr"] == lr])) for lr in args.lrs}
    best = max(means, key=means.get)
    save_json(FED_DIR / "lr_selection.json",
              {"rule": "highest mean val macro-F1 at the last round, natural fp32",
               "mean_val_macro_f1": {str(k): v for k, v in means.items()},
               "selected_lr": best, "seeds": args.seeds, "rounds": args.rounds,
               "config_sha256": hashes})
    print(f"Selected learning rate {best} from {means}")


def verify_archive(raw, lock):
    """Read-only audit of the published pre-hash results. Never invent missing hashes."""
    if lock.get("version") is not None:
        raise ValueError("For versioned runs use --phase final with the original settings")
    with (FED_DIR / "per_seed.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(exp, seed) for exp in EXPERIMENTS for seed in lock["seeds"]}
    if len(rows) != len(expected) or {(r["experiment"], int(r["seed"])) for r in rows} != expected:
        raise ValueError("Missing or duplicate archived runs")
    for row in rows:
        seed = int(row["seed"])
        folder = FED_DIR / row["experiment"] / f"seed{seed}"
        split = load_split(seed, raw=raw)
        cfg = read_json(folder / "config.json")
        keys = ("rounds", "clients", "local_epochs", "batch_size", "weight_decay")
        if (any(cfg[k] != lock[k] for k in keys) or cfg["seed"] != seed
                or cfg["experiment"] != row["experiment"] or cfg["lr"] != lock["locked_lr"]
                or cfg["manifest_sha256"] != split["manifest"]["manifest_sha256"]):
            raise ValueError(f"Archived configuration mismatch at {folder}")
        values = training_row(folder, cfg)
        values.update(test_eval(folder, split["test"], None, legacy=True))
        for key, value in values.items():
            stored = row[key.replace("_MiB", "_MB")]
            matches = stored == value if isinstance(value, str) else np.isclose(float(stored), value)
            if not matches:
                raise ValueError(f"Archived {key} mismatch at {folder}")
    print(f"Verified {len(rows)} archived prediction sets and round histories. "
          "Original checkpoint hashes unavailable.")


def phase_final(args, raw):
    path = FED_DIR / "evaluation_lock.json"
    prior = read_json(path) if path.exists() else None
    if prior is not None and prior.get("version") != 2:
        raise ValueError("Archived lock lacks checkpoint hashes. Use --phase verify or a fresh --out-dir")
    selection_path = FED_DIR / "lr_selection.json"
    selection = read_json(selection_path) if selection_path.exists() else None
    if args.lr is None:
        if selection is None:
            raise ValueError("Run --phase lr first or pass --lr")
        args.lr = selection["selected_lr"]
    if selection is not None:
        means = selection["mean_val_macro_f1"]
        if (selection["seeds"] != args.seeds or selection["rounds"] != args.rounds
                or selection["selected_lr"] != args.lr or not means
                or float(max(means, key=means.get)) != args.lr
                or not selection.get("config_sha256")):
            raise ValueError("Final settings differ from learning-rate selection")
    lock = dict(version=2, locked_lr=args.lr, experiments=EXPERIMENTS, seeds=args.seeds,
                rounds=args.rounds, clients=args.clients, local_epochs=args.local_epochs,
                batch_size=args.batch_size, weight_decay=args.weight_decay,
                selection_sha256=digest(selection_path) if selection else None,
                bootstrap_samples=C.N_BOOTSTRAP, bootstrap_seed=C.BOOTSTRAP_SEED)
    if prior is not None and any(prior.get(k) != v for k, v in lock.items()):
        raise ValueError("Evaluation lock mismatch. Use a fresh --out-dir")
    if prior is None and (any(FED_DIR.glob("*/seed*/test_*")) or (FED_DIR / "summary.csv").exists()):
        raise ValueError("Unbound test results without an evaluation lock")

    # Finish and verify every training arm before any official prediction.
    splits = {seed: load_split(seed, raw=raw) for seed in args.seeds}
    runs, records = [], {}
    for exp in EXPERIMENTS:
        for seed, split in splits.items():
            out = FED_DIR / exp / f"seed{seed}"
            expected = settings(exp, seed, args, split)
            if prior is None and exp == "natural" and selection:
                source = search_folder(args.lr, seed)
                verified_run(source, expected)
                if digest(source / "config.json") != selection["config_sha256"].get(f"{lr_tag(args.lr)}/{seed}"):
                    raise ValueError("Selected search run has changed")
                if not out.exists():
                    out.mkdir(parents=True)
                    for name in (*TRAIN_FILES, "config.json"):
                        shutil.copyfile(source / name, out / name)
                if digest(out / "config.json") != digest(source / "config.json"):
                    raise ValueError("Natural run differs from selected search trial")
            elif prior is None and not out.exists():
                run(exp, seed, args, split, out)
            cfg = verified_run(out, expected)
            sha = cfg["sha256"]["model.pt"]
            records[f"{exp}/{seed}"] = dict(checkpoint_sha256=sha,
                                            config_sha256=digest(out / "config.json"))
            runs.append((out, split["test"], sha, training_row(out, cfg)))
    lock["runs"] = records
    if prior is None:
        lock["locked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(lock, stream, indent=2)
    elif prior.get("runs") != records:
        raise ValueError("Artifacts differ from evaluation lock")

    rows = []
    for out, test, sha, row in runs:
        if (FED_DIR / "per_seed.csv").exists() and not (out / "test_predictions.csv").exists():
            raise ValueError(f"Missing locked predictions at {out}")
        row.update(test_eval(out, test, sha))
        rows.append(row)
    write_csv(FED_DIR / "per_seed.csv", rows)

    # mean + sd over seeds for each experiment
    summary = []
    for exp in EXPERIMENTS:
        r = [x for x in rows if x["experiment"] == exp]
        f1 = np.array([x["test_macro_f1"] for x in r]) * 100
        summary.append({"experiment": exp, "lr": args.lr, "n_seeds": len(r),
                        "test_macro_f1_mean": round(f1.mean(), 2),
                        "test_macro_f1_sd": round(f1.std(ddof=1), 2) if len(f1) > 1 else 0.0,
                        "test_accuracy_mean": round(np.mean([x["test_accuracy"] for x in r]) * 100, 2),
                        "participant_f1_median_mean": round(np.mean([x["participant_f1_median"] for x in r]) * 100, 2),
                        "participant_f1_min_mean": round(np.mean([x["participant_f1_min"] for x in r]) * 100, 2),
                        "upload_MiB": round(np.mean([x["upload_MiB"] for x in r]), 3),
                        "download_MiB": round(np.mean([x["download_MiB"] for x in r]), 3),
                        "total_MiB": round(np.mean([x["total_MiB"] for x in r]), 3)})
    # paired difference vs natural at the same seed
    nat = {x["seed"]: x["test_macro_f1"] for x in rows if x["experiment"] == "natural"}
    for exp in ("iid", "int8"):
        diffs = [(x["test_macro_f1"] - nat[x["seed"]]) * 100 for x in rows
                 if x["experiment"] == exp and x["seed"] in nat]
        s = next(s for s in summary if s["experiment"] == exp)
        s["paired_diff_vs_natural_mean"] = round(float(np.mean(diffs)), 2)
        s["paired_diff_vs_natural_sd"] = round(float(np.std(diffs, ddof=1)), 2) if len(diffs) > 1 else 0.0
    write_csv(FED_DIR / "summary.csv", summary)
    print("\n=== federated summary (test macro-F1 in %) ===")
    for s in summary:
        print(f"  {s['experiment']:<8} {s['test_macro_f1_mean']:6.2f} ± {s['test_macro_f1_sd']:.2f}   "
              f"upload {s['upload_MiB']:.2f} MiB   total {s['total_MiB']:.2f} MiB")
    print(f"Saved per_seed.csv and summary.csv in {FED_DIR}")


def phase_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lock = read_json(FED_DIR / "evaluation_lock.json")
    colors = {"natural": "#2a78d6", "iid": "#eb6834", "int8": "#1baf7a"}
    labels = {"natural": "Natural (1 participant = 1 client)", "iid": "IID control",
              "int8": "Natural + INT8 uploads"}
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # convergence, mean val macro f1 per round, band = min to max over seeds
    fig, ax = plt.subplots(figsize=(8, 5))
    for exp in EXPERIMENTS:
        hs = []
        for seed in lock["seeds"]:
            with (FED_DIR / exp / f"seed{seed}" / "history.csv").open(encoding="utf-8") as stream:
                hs.append([float(row["val_macro_f1"]) for row in csv.DictReader(stream)])
        a = np.vstack(hs) * 100
        r = np.arange(1, a.shape[1] + 1)
        ax.plot(r, a.mean(0), color=colors[exp], lw=2, label=labels[exp],
                ls="--" if exp == "int8" else "-")
        ax.fill_between(r, a.min(0), a.max(0), color=colors[exp], alpha=0.15, lw=0)
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.set_title(f"UCI HAR federated convergence (seeds: {len(lock['seeds'])}, band = range)", loc="left")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "federated_convergence.png", dpi=200)
    plt.close(fig)

    # communication, upload / download / total in separate panels
    with open(FED_DIR / "summary.csv", encoding="utf-8") as f:
        summ = list(csv.DictReader(f))
    names = [s["experiment"] for s in summ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, col, title in zip(axes, ["upload_MiB", "download_MiB", "total_MiB"],
                              ["Upload (MiB)", "Download (MiB)", "Total (MiB)"]):
        vals = [float(s[col if col in s else col.replace("_MiB", "_MB")]) for s in summ]
        ax.barh(names, vals, color=[colors[n] for n in names], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=9)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, max(vals) * 1.25)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"Simulated HAR payload over {lock['rounds']} rounds ({lock['clients']} clients)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "federated_communication.png", dpi=200)
    plt.close(fig)

    # per person table for the test people, mean over seeds
    rows = []
    for exp in EXPERIMENTS:
        per = {}
        for seed in lock["seeds"]:
            p = FED_DIR / exp / f"seed{seed}" / "test_metrics.json"
            for subj, v in json.loads(p.read_text(encoding="utf-8"))["per_participant_macro_f1"].items():
                if v is not None:
                    per.setdefault(subj, []).append(v * 100)
        for subj, vs in sorted(per.items(), key=lambda kv: int(kv[0])):
            rows.append({"experiment": exp, "participant": subj,
                         "macro_f1_mean": round(float(np.mean(vs)), 2), "n_seeds": len(vs)})
    write_csv(FED_DIR / "per_participant.csv", rows)
    print(f"Saved figures in {FIG_DIR} and per_participant.csv in {FED_DIR}")


def main():
    p = argparse.ArgumentParser(description="federated learning on uci har (step 6)")
    p.add_argument("--phase", choices=["lr", "final", "plot", "verify"], default="lr")
    p.add_argument("--lrs", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--lr", type=float, default=None, help="Fixed rate for a fresh final run without a search")
    p.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--clients", type=int, default=17)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--out-dir", type=Path, help="Separate experiment directory (figures in its figures subfolder)")
    p.add_argument("--quick", action="store_true", help="2 rounds, seed 42, saves to results/federated_quick")
    args = p.parse_args()

    global FED_DIR, FIG_DIR
    if args.quick:
        args.rounds, args.seeds, args.lrs = 2, [42], [0.03]
        FED_DIR = C.DEFAULT_OUT_DIR / "federated_quick"
        FIG_DIR = C.DEFAULT_FIG_DIR / "federated_quick"

    if args.out_dir:
        FED_DIR, FIG_DIR = args.out_dir, args.out_dir / "figures"
    if (min(args.rounds, args.batch_size, args.clients, args.local_epochs) < 1
            or len(set(args.seeds)) != len(args.seeds)
            or len(set(map(lr_tag, args.lrs))) != len(args.lrs)
            or any(not np.isfinite(v) or v <= 0 for v in args.lrs)
            or args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0)
            or not np.isfinite(args.weight_decay) or args.weight_decay < 0):
        p.error("Expected positive counts and learning rates, distinct seeds/rates and nonnegative decay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase == "plot":
        phase_plot(args)
        return
    raw = load_raw()
    if args.phase == "verify":
        verify_archive(raw, read_json(FED_DIR / "evaluation_lock.json"))
    elif args.phase == "lr":
        phase_lr(args, raw)
        if args.quick:
            phase_final(args, raw)
            phase_plot(args)
    else:
        phase_final(args, raw)


if __name__ == "__main__":
    main()
