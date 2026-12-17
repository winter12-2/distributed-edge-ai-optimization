"""Train final-epoch B/C candidates. No test inference here."""
import argparse
import platform

import torch

import har_config as C
import har_data as D
import har_metrics as M
import har_plots as P
from har_model import WideCNN, param_report
from run_fast_track import digest, read_json, write_csv
from train_rung_a import predict, train_one

ROOT = C.DEFAULT_OUT_DIR
OUT = ROOT / "ladder"
FIG = C.DEFAULT_FIG_DIR / "ladder"
FAST = ROOT / "fast_track"
RATES = (0.001, 0.003)
RECIPES = {"B": dict(optimizer="Adam", lr=0.001, epochs=5)}
for rate in RATES:
    RECIPES[f"C_{rate}"] = dict(optimizer="AdamW", max_lr=rate, epochs=40,
                               scheduler="OneCycleLR per update", weight_decay=0.05,
                               label_smoothing=0.1)


def matched_split(raw, seed):
    split = D.load_split(seed, raw=raw)
    baseline = read_json(FAST / "evaluation_lock.json")
    run = baseline["runs"][str(seed)]
    if (split["manifest"]["manifest_sha256"] != run["manifest_sha256"]
            or digest(D.norm_path(ROOT, seed)) != run["artifacts_sha256"]["normalization"]
            or D.dataset_fingerprint(C.DEFAULT_DATA_DIR) != baseline["dataset_fingerprint"]):
        raise ValueError(f"Data or preprocessing differs from locked baseline for seed {seed}")
    return split


def run_dir(candidate, seed):
    return OUT / candidate / f"seed{seed}"


def config(candidate, seed, split):
    return dict(**RECIPES[candidate], seed=seed, model="WideCNN", widths=[32, 64, 96],
                batch_size=64, loss="cross_entropy", checkpoint="final epoch",
                device="cpu", threads=1, torch_version=str(torch.__version__),
                python=platform.python_version(), platform=platform.platform(),
                manifest_sha256=split["manifest"]["manifest_sha256"],
                normalization_sha256=digest(D.norm_path(ROOT, seed)))


def reload_model(folder):
    model = WideCNN()
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return model.eval()


def train(candidate, seed, split):
    folder = run_dir(candidate, seed)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = config(candidate, seed, split)
    checkpoint = folder / "model.pt"
    record = folder / "config.json"
    if record.exists() and checkpoint.exists():
        saved = read_json(record)
        if (any(saved[k] != v for k, v in cfg.items())
                or saved["checkpoint_sha256"] != digest(checkpoint)):
            raise ValueError(f"Existing run differs from requested configuration: {folder}")
        print("Reusing", folder)
        return
    print(f"Training {candidate} seed {seed}", flush=True)
    model, history = train_one(seed, split, verbose=False, model_factory=WideCNN, recipe=cfg)
    torch.save(model.state_dict(), checkpoint)
    restored = reload_model(folder)
    val = split["val"]
    logits = predict(restored, val["X"])
    torch.testing.assert_close(logits, predict(model, val["X"]), rtol=0, atol=0)
    if logits.shape != (len(val["y"]), C.N_CLASSES) or not torch.isfinite(logits).all():
        raise ValueError("Invalid validation logits")
    metrics = M.evaluate(val["y"], logits.argmax(1).numpy(), val["subject"])
    if metrics["macro_f1"] != history[-1]["val_macro_f1"]:
        raise ValueError("Checkpoint differs from final epoch")
    M.save_json(folder / "val_metrics.json", metrics)
    write_csv(folder / "history.csv", history)
    P.training_curves(history, FIG / f"{candidate}_seed{seed}.png",
                      f"UCI HAR   |   {candidate.replace('_', ' peak LR ')}   |   seed {seed}")
    M.save_json(record, dict(**cfg, params=param_report(model), checkpoint_sha256=digest(checkpoint)))
    print(f"Reload verified, validation macro-F1 {metrics['macro_f1']:.4%}, "
          f"{sum(h['seconds'] for h in history):.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=C.SEEDS, default=C.SEEDS)
    parser.add_argument("--candidates", nargs="+", choices=list(RECIPES), default=list(RECIPES))
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = D.load_raw()
    D.verify_dataset(raw)
    for seed in args.seeds:
        split = matched_split(raw, seed)
        for candidate in args.candidates:
            train(candidate, seed, split)
