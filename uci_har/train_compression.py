"""Prepare classifier INT8 and run paired dense/pruned HAR recovery on validation only."""
import argparse
import platform

import torch

import har_config as C
import har_data as D
import har_edge as E
import har_metrics as M
from har_model import param_report
from run_fast_track import digest, read_json, write_csv
from train_ladder import OUT as LADDER, matched_split, reload_model, run_dir
from train_rung_a import predict, set_determinism, train_one

OUT = C.DEFAULT_OUT_DIR / "compression"
FIG = C.DEFAULT_FIG_DIR / "compression"
BASE = "base"
INT8 = "classifier_int8"
DENSE = "dense_continuation"
PRUNED = "one_shot"
METHODS = (BASE, INT8, DENSE, PRUNED)
RECOVERY = dict(epochs=20, optimizer="AdamW", batch_size=64, scheduler="cosine per epoch",
                max_lr=0.0005, min_lr=0.00005, weight_decay=0.05, label_smoothing=0.1,
                loss="cross_entropy", checkpoint="final epoch")
KEEP = 0.625
BACKEND = "onednn"


def settings(seed, split):
    path = LADDER / "evaluation_lock.json"
    lock = read_json(path)
    candidate = lock["compression_base"]
    record = lock["runs"][str(seed)][candidate]
    if (candidate != lock["selected_c"] or record["seed"] != seed
            or record["manifest_sha256"] != split["manifest"]["manifest_sha256"]
            or record["normalization_sha256"] != digest(D.norm_path(C.DEFAULT_OUT_DIR, seed))
            or record["checkpoint_sha256"] != digest(run_dir(candidate, seed) / "model.pt")):
        raise ValueError(f"Expected the locked Rung C checkpoint and split for seed {seed}")
    return dict(seed=seed, candidate=candidate, base_sha256=record["checkpoint_sha256"],
                manifest_sha256=record["manifest_sha256"], ladder_lock_sha256=digest(path),
                torch_version=str(torch.__version__), python=platform.python_version(),
                device="cpu", threads=1, backend=BACKEND, recovery=RECOVERY,
                channel_keep_ratio=KEEP, ranking="absolute BatchNorm scale", min_channels=8)


def account(model):
    params = param_report(model)
    macs = E.mac_counts(model, C.WINDOW_LEN)
    return dict(**params, per_layer_macs=macs, estimated_macs=sum(macs.values()),
                per_layer_shares={k: v / params["total_params"]
                                  for k, v in params["per_layer_params"].items()})


def export(folder, model, val, backend=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "inference.pt"
    info = account(model)
    if backend:
        model = E.classifier_int8(model, backend)
    E.save_export(path, model, backend)
    restored = E.load_export(path)
    logits = predict(restored, val["X"])
    torch.testing.assert_close(logits, predict(model, val["X"]), atol=0, rtol=0)
    metrics = M.evaluate(val["y"], logits.argmax(1).numpy(), val["subject"])
    M.save_json(folder / "val_metrics.json", metrics)
    return dict(**info, serialized_bytes=path.stat().st_size, artifact_sha256=digest(path),
                val_macro_f1=metrics["macro_f1"])


def verify(folder, cfg):
    record = read_json(folder / "config.json")
    if record["settings"] != cfg:
        raise ValueError(f"Configuration mismatch at {folder}")
    for name in METHODS:
        if digest(folder / name / "inference.pt") != record["models"][name]["artifact_sha256"]:
            raise ValueError(f"Changed export for {name} at {folder}")
    return record


def prepare(seed, split):
    cfg = settings(seed, split)
    folder = OUT / f"seed{seed}"
    if (folder / "config.json").exists():
        verify(folder, cfg)
        print(f"Verified existing seed {seed}")
        return
    if (OUT / "evaluation_lock.json").exists():
        raise ValueError("Refusing to replace locked artifacts")
    set_determinism(seed)
    base = reload_model(run_dir(cfg["candidate"], seed))
    val = split["val"]
    compact, channels, error = E.prune_wide(base, KEEP, torch.from_numpy(val["X"]))
    models = {BASE: export(folder / BASE, base, val),
              INT8: export(folder / INT8, base, val, BACKEND)}
    pre = predict(compact, val["X"]).argmax(1).numpy()
    before = M.evaluate(val["y"], pre, val["subject"])
    print(seed, "masked max error", error, "pre-recovery F1", before["macro_f1"], flush=True)
    for name, model in [(DENSE, base), (PRUNED, compact)]:
        trained, history = train_one(seed, split, verbose=False, model_factory=lambda: model,
                                     recipe=RECOVERY)
        models[name] = export(folder / name, trained, val)
        if models[name]["val_macro_f1"] != history[-1]["val_macro_f1"]:
            raise ValueError("Reloaded model differs from final epoch")
        write_csv(folder / name / "history.csv", history)
        print(seed, name, models[name]["serialized_bytes"], history[-1], flush=True)
    M.save_json(folder / "config.json", dict(settings=cfg, models=models, kept_channels=channels,
                max_masked_logit_error=error, before_recovery=before))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=C.SEEDS, default=C.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = D.load_raw()
    D.verify_dataset(raw)
    for seed in args.seeds:
        prepare(seed, matched_split(raw, seed))
