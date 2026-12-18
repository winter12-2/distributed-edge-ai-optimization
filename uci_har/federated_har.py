# step 6 - federated learning on uci har
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import har_config as C
from har_data import assert_disjoint, load_raw, load_split
from har_metrics import evaluate, participant_bootstrap, save_json, save_predictions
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
    allidx = np.concatenate(parts)
    assert len(allidx) == n_windows, "partition size doesnt match train windows"
    assert np.array_equal(np.sort(allidx), np.arange(n_windows)), \
        "a train window is missing or shows up twice"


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


# one federated run (one experiment, one seed)
def run(experiment: str, seed: int, args, raw: dict, out_dir: Path,
        evaluate_test: bool) -> dict:
    split = load_split(seed, raw=raw)
    manifest = split["manifest"]
    assert_disjoint(manifest)
    tr, va, te = split["train"], split["val"], split["test"]
    assert set(tr["subject"].tolist()) == set(manifest["train_participants"])
    assert len(manifest["train_participants"]) == args.clients, \
        f"expected {args.clients} train people, got {len(manifest['train_participants'])}"

    if experiment == "iid":
        parts = iid_partition(len(tr["y"]), args.clients, seed)
    else:
        parts = natural_partition(tr["subject"], manifest["train_participants"])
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
    Xva, Xte = torch.from_numpy(va["X"]), torch.from_numpy(te["X"])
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

        # all 17 clients take part every round
        cum_up += up_b * len(parts)
        cum_down += down_b * len(parts)
        pred, _ = predict(model, Xva)
        m = evaluate(va["y"], pred, va["subject"])
        history.append({"round": rnd, "val_macro_f1": round(m["macro_f1"], 5),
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

    cfg = {"experiment": experiment, "seed": seed, "lr": args.lr, "rounds": args.rounds,
           "clients": args.clients, "local_epochs": args.local_epochs,
           "batch_size": args.batch_size, "momentum": 0.9, "weight_decay": args.weight_decay,
           "upload": "INT8 deltas, per-tensor symmetric" if int8 else "FP32",
           "download": "FP32", "aggregation": "sample-weighted FedAvg",
           "batchnorm_policy": "running stats sample-weighted, num_batches_tracked = max",
           "initialization": "from scratch (torch.manual_seed(seed))",
           "model": "WideCNN (Rung B/C architecture)", "params": param_report(model),
           "manifest_sha256": manifest["manifest_sha256"],
           "upload_bytes_per_client_round": up_b, "download_bytes_per_client_round": down_b}
    save_json(out_dir / "config.json", cfg)

    row = {"experiment": experiment, "seed": seed, "lr": args.lr,
           "val_macro_f1": m["macro_f1"],
           "upload_MB": cum_up / 1024 ** 2, "download_MB": cum_down / 1024 ** 2,
           "total_MB": (cum_up + cum_down) / 1024 ** 2,
           "mean_round_time_s": float(np.mean([h["round_time_s"] for h in history])),
           "completion_rate": 1.0, "manifest_sha256": manifest["manifest_sha256"]}
    if evaluate_test:
        row.update(test_eval(model, Xte, te, out_dir))
    return row


def test_eval(model, Xte, te, out_dir: Path) -> dict:
    # official test people, only called once per locked config
    pred, prob = predict(model, Xte)
    m = evaluate(te["y"], pred, te["subject"])
    m["bootstrap"] = participant_bootstrap(te["y"], pred, te["subject"])
    save_json(out_dir / "test_metrics.json", m)
    save_predictions(out_dir / "test_predictions.csv", te["y"], pred, te["subject"], prob)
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
def phase_lr(args, raw):
    # natural fedavg at each lr, val only. picks the lr with the best mean val
    # macro f1 at the last round
    rows = []
    for lr in args.lrs:
        args.lr = lr
        for seed in args.seeds:
            out = FED_DIR / "lr_search" / lr_tag(lr) / f"seed{seed}"
            rows.append(run("natural", seed, args, raw, out, evaluate_test=False))
    write_csv(FED_DIR / "lr_search" / "per_seed.csv", rows)
    means = {lr: float(np.mean([r["val_macro_f1"] for r in rows if r["lr"] == lr])) for lr in args.lrs}
    best = max(means, key=means.get)
    save_json(FED_DIR / "lr_selection.json",
              {"rule": "highest mean val macro-F1 at the last round, natural fp32",
               "mean_val_macro_f1": {str(k): v for k, v in means.items()},
               "selected_lr": best, "seeds": args.seeds, "rounds": args.rounds})
    print("\nmean val macro-F1:", {k: round(v, 4) for k, v in means.items()})
    print(f"picked lr: {best}  (saved to results/federated/lr_selection.json)")


def phase_final(args, raw):
    if args.lr is None:
        sel = FED_DIR / "lr_selection.json"
        assert sel.exists(), "run --phase lr first, or pass --lr"
        args.lr = json.loads(sel.read_text(encoding="utf-8"))["selected_lr"]
    # lock the config before touching the test set
    save_json(FED_DIR / "evaluation_lock.json",
              {"locked_lr": args.lr, "experiments": EXPERIMENTS, "seeds": args.seeds,
               "rounds": args.rounds, "clients": args.clients, "local_epochs": args.local_epochs,
               "batch_size": args.batch_size, "weight_decay": args.weight_decay,
               "locked_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    rows = []
    for exp in EXPERIMENTS:
        for seed in args.seeds:
            out = FED_DIR / exp / f"seed{seed}"
            reuse = FED_DIR / "lr_search" / lr_tag(args.lr) / f"seed{seed}"
            if exp == "natural" and (reuse / "model.pt").exists():
                # natural at the picked lr already ran in the lr search, so reuse it
                # and just do the test eval
                print(f"  [natural seed {seed}] reusing the lr search run at lr {args.lr}")
                out.mkdir(parents=True, exist_ok=True)
                for name in ("history.csv", "clients.csv", "config.json", "val_metrics.json", "model.pt"):
                    (out / name).write_bytes((reuse / name).read_bytes())
                split = load_split(seed, raw=raw)
                model = WideCNN()
                model.load_state_dict(torch.load(out / "model.pt", map_location="cpu", weights_only=True))
                with open(FED_DIR / "lr_search" / "per_seed.csv", encoding="utf-8") as f:
                    prev = next(r for r in csv.DictReader(f)
                                if float(r["lr"]) == args.lr and int(r["seed"]) == seed)
                row = {k: (float(v) if k not in ("experiment", "manifest_sha256") else v)
                       for k, v in prev.items()}
                row["seed"] = seed
                row.update(test_eval(model, torch.from_numpy(split["test"]["X"]), split["test"], out))
            else:
                row = run(exp, seed, args, raw, out, evaluate_test=True)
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
                        "upload_MB": round(np.mean([x["upload_MB"] for x in r]), 3),
                        "download_MB": round(np.mean([x["download_MB"] for x in r]), 3),
                        "total_MB": round(np.mean([x["total_MB"] for x in r]), 3)})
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
              f"upload {s['upload_MB']:.2f} MB   total {s['total_MB']:.2f} MB")
    print("saved results/federated/per_seed.csv and summary.csv")


def phase_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"natural": "#2a78d6", "iid": "#eb6834", "int8": "#1baf7a"}
    labels = {"natural": "Natural (1 participant = 1 client)", "iid": "IID control",
              "int8": "Natural + INT8 uploads"}
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # convergence, mean val macro f1 per round, band = min to max over seeds
    fig, ax = plt.subplots(figsize=(8, 5))
    for exp in EXPERIMENTS:
        hs = [np.loadtxt(p, delimiter=",", skiprows=1, usecols=1)
              for p in sorted((FED_DIR / exp).glob("seed*/history.csv"))]
        if not hs:
            continue
        a = np.vstack(hs) * 100
        r = np.arange(1, a.shape[1] + 1)
        ax.plot(r, a.mean(0), color=colors[exp], lw=2, label=labels[exp],
                ls="--" if exp == "int8" else "-")
        ax.fill_between(r, a.min(0), a.max(0), color=colors[exp], alpha=0.15, lw=0)
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.set_title("UCI HAR federated convergence (mean over 3 seeds, band = range)", loc="left")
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
    for ax, col, title in zip(axes, ["upload_MB", "download_MB", "total_MB"],
                              ["Upload (MB)", "Download (MB)", "Total (MB)"]):
        vals = [float(s[col]) for s in summ]
        ax.barh(names, vals, color=[colors[n] for n in names], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=9)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, max(vals) * 1.25)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("UCI HAR federated communication over 30 rounds (17 clients)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "federated_communication.png", dpi=200)
    plt.close(fig)

    # per person table for the test people, mean over seeds
    rows = []
    for exp in EXPERIMENTS:
        per = {}
        for p in sorted((FED_DIR / exp).glob("seed*/test_metrics.json")):
            for subj, v in json.loads(p.read_text(encoding="utf-8"))["per_participant_macro_f1"].items():
                if v is not None:
                    per.setdefault(subj, []).append(v * 100)
        for subj, vs in sorted(per.items(), key=lambda kv: int(kv[0])):
            rows.append({"experiment": exp, "participant": subj,
                         "macro_f1_mean": round(float(np.mean(vs)), 2), "n_seeds": len(vs)})
    write_csv(FED_DIR / "per_participant.csv", rows)
    print("saved figures/federated/federated_convergence.png, federated_communication.png "
          "and results/federated/per_participant.csv")


def main():
    p = argparse.ArgumentParser(description="federated learning on uci har (step 6)")
    p.add_argument("--phase", choices=["lr", "final", "plot"], default="lr")
    p.add_argument("--lrs", type=float, nargs="+", default=[0.01, 0.03])
    p.add_argument("--lr", type=float, default=None, help="final phase: use this lr instead of the picked one")
    p.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--clients", type=int, default=17)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--quick", action="store_true", help="2 rounds, seed 42, saves to results/federated_quick")
    args = p.parse_args()

    global FED_DIR, FIG_DIR
    if args.quick:
        args.rounds, args.seeds, args.lrs = 2, [42], [0.03]
        FED_DIR = C.DEFAULT_OUT_DIR / "federated_quick"
        FIG_DIR = C.DEFAULT_FIG_DIR / "federated_quick"

    if args.phase == "plot":
        phase_plot(args)
        return
    raw = load_raw()
    if args.phase == "lr":
        phase_lr(args, raw)
        if args.quick:
            phase_final(args, raw)
            phase_plot(args)
    else:
        phase_final(args, raw)


if __name__ == "__main__":
    main()