# trains rung a (5 epochs, adam 1e-3, batch 64, cross entropy)
import argparse
import csv
import json
import os
import platform
import random
import time
from pathlib import Path

# has to be set before torch starts so cuda is deterministic
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import har_config as C
import har_data as D
import har_metrics as M
import har_plots as P
from har_model import RungA, param_report

RECIPE = {
    "model": "RungA",
    "architecture": "Conv1d 9->8 k5 p2, ReLU, MaxPool2, Conv1d 8->16 k5 p2, "
                    "ReLU, MaxPool2, Flatten 16x32, Linear 512->6",
    "optimizer": "Adam",
    "lr": 1e-3,
    "epochs": 5,
    "batch_size": 64,
    "loss": "cross_entropy",
    "checkpoint_rule": "final epoch (epoch 5)",
    "device": "cpu",
}


def set_determinism(seed: int) -> None:
    # fix all the seeds so the same seed gives the same model
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model, X, batch_size=512):
    model.eval()
    logits = torch.cat([model(torch.from_numpy(X[i:i + batch_size]))
                        for i in range(0, len(X), batch_size)])
    return logits


def train_one(seed: int, split: dict, verbose: bool = True, *,
              model_factory=RungA, recipe=RECIPE):
    # trains one seed, returns the model and the per epoch history
    set_determinism(seed)
    tr, va = split["train"], split["val"]
    ds = TensorDataset(torch.from_numpy(tr["X"]), torch.from_numpy(tr["y"]))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=recipe["batch_size"], shuffle=True,
                        generator=gen, num_workers=0)

    model = model_factory()
    scheduler = None
    if recipe["optimizer"] == "AdamW":
        opt = torch.optim.AdamW(model.parameters(), lr=recipe["max_lr"],
                                weight_decay=recipe["weight_decay"])
        if recipe.get("scheduler") == "cosine per epoch":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=recipe["epochs"] - 1, eta_min=recipe["min_lr"])
        else:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=recipe["max_lr"], epochs=recipe["epochs"], steps_per_epoch=len(loader))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=recipe["lr"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=recipe.get("label_smoothing", 0.0))
    yv = torch.from_numpy(va["y"])
    history = []
    for epoch in range(1, recipe["epochs"] + 1):
        model.train()
        epoch_lr = opt.param_groups[0]["lr"]
        t0, total, n = time.time(), 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            if isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                scheduler.step()
            total += loss.item() * len(yb)
            n += len(yb)
        logits = predict(model, va["X"])
        val_loss = loss_fn(logits, yv).item()
        pred = logits.argmax(1).numpy()
        h = {
            "epoch": epoch,
            "train_loss": total / n,
            "val_loss": val_loss,
            "val_macro_f1": M.macro_f1(va["y"], pred),
            "val_accuracy": M.accuracy(va["y"], pred),
            "seconds": time.time() - t0,
        }
        if isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
            h.update(lr=epoch_lr, updates=epoch * len(loader))
            if epoch < recipe["epochs"]:
                scheduler.step()
        elif scheduler is not None:
            h.update(updates=scheduler.last_epoch, lr_next=opt.param_groups[0]["lr"])
        history.append(h)
        if verbose:
            print(f"    epoch {epoch}: train loss {h['train_loss']:.4f}  "
                  f"val loss {h['val_loss']:.4f}  val macro-F1 {100 * h['val_macro_f1']:.2f}  "
                  f"val acc {100 * h['val_accuracy']:.2f}")
    return model, history


def max_weight_diff(a: nn.Module, b: nn.Module) -> float:
    # biggest weight difference between two models (0 = identical)
    sa, sb = a.state_dict(), b.state_dict()
    return max((sa[k] - sb[k]).abs().max().item() for k in sa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(C.DEFAULT_DATA_DIR))
    ap.add_argument("--out-dir", default=str(C.DEFAULT_OUT_DIR))
    ap.add_argument("--fig-dir", default=str(C.DEFAULT_FIG_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--check-repro", action="store_true",
                    help="Train each seed twice and confirm identical weights.")
    args = ap.parse_args()
    torch.set_num_threads(1)  # 1 thread so its deterministic on cpu
    out = Path(args.out_dir)
    raw = D.load_raw(args.data_dir)

    summary = []
    for seed in args.seeds:
        split = D.load_split(seed, args.data_dir, out, raw=raw)   # also checks no overlap
        m = split["manifest"]
        run_dir = out / "rung_a" / f"seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Rung A, seed {seed}: {len(split['train']['y'])} train windows "
              f"({len(m['train_participants'])} participants), "
              f"{len(split['val']['y'])} val windows (participants {m['val_participants']})")

        model, history = train_one(seed, split)

        # train again with the same seed and compare weights
        repro = None
        if args.check_repro:
            print("    rerunning same seed to check reproducibility ...")
            model2, history2 = train_one(seed, split, verbose=False)
            diff = max_weight_diff(model, model2)
            repro = {"max_abs_weight_diff": diff, "identical": diff == 0.0,
                     "val_macro_f1_run1": history[-1]["val_macro_f1"],
                     "val_macro_f1_run2": history2[-1]["val_macro_f1"]}
            status = "OK" if diff == 0.0 else "MISMATCH"
            print(f"    reproducibility: max weight difference {diff:.3e}  [{status}]")

        # save checkpoint, config and history
        params = param_report(model)
        cfg = {
            **RECIPE,
            "seed": seed,
            "manifest": f"manifests/manifest_seed{seed}.json",
            "manifest_sha256": m["manifest_sha256"],
            "normalization": f"manifests/norm_seed{seed}.json",
            "n_train_windows": int(len(split["train"]["y"])),
            "n_val_windows": int(len(split["val"]["y"])),
            "params": params,
            "reproducibility_check": repro,
            "torch_version": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        }
        torch.save({"state_dict": model.state_dict(), "config": cfg},
                   run_dir / "model_epoch5.pt")
        M.save_json(run_dir / "config.json", cfg)
        M.save_json(run_dir / "history.json", history)
        with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)

        # final val metrics, predictions and curves
        logits = predict(model, split["val"]["X"])
        prob = torch.softmax(logits, 1).numpy()
        pred = prob.argmax(1)
        ev = M.evaluate(split["val"]["y"], pred, split["val"]["subject"])
        M.save_json(run_dir / "val_metrics.json", ev)
        M.save_predictions(run_dir / "val_predictions.csv", split["val"]["y"], pred,
                           split["val"]["subject"], prob)
        P.training_curves(history, Path(args.fig_dir) / f"rung_a_curves_seed{seed}.png",
                          f"Rung A, seed {seed} (validation participants {m['val_participants']})")
        print(f"    params {params['total_params']} "
              f"(classifier {params['classifier_params']}, "
              f"{100 * params['classifier_share']:.1f}%), "
              f"final val macro-F1 {100 * ev['macro_f1']:.2f}")
        summary.append({"seed": seed, "val_macro_f1": ev["macro_f1"],
                        "val_accuracy": ev["accuracy"],
                        "reproducible": None if repro is None else repro["identical"]})

    M.save_json(out / "rung_a" / f"summary_seeds{'_'.join(map(str, args.seeds))}.json", summary)
    print("Done.")


if __name__ == "__main__":
    main()
