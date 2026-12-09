# random forest on the 561 features
import argparse
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

import har_config as C
import har_data as D
import har_metrics as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(C.DEFAULT_DATA_DIR))
    ap.add_argument("--out-dir", default=str(C.DEFAULT_OUT_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    out = Path(args.out_dir)
    raw = D.load_raw(args.data_dir)

    summary = []
    for seed in args.seeds:
        split = D.load_split(seed, args.data_dir, out, raw=raw, normalize=False)
        m = split["manifest"]
        tr, va = split["train"], split["val"]
        run_dir = out / "rf" / f"seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        rf = RandomForestClassifier(n_estimators=C.RF_N_TREES, max_depth=C.RF_MAX_DEPTH,
                                    random_state=seed, n_jobs=args.n_jobs)
        t0 = time.time()
        rf.fit(tr["features"], tr["y"])
        fit_s = time.time() - t0

        blob = pickle.dumps(rf, protocol=pickle.HIGHEST_PROTOCOL)
        (run_dir / "model.pkl").write_bytes(blob)

        prob = rf.predict_proba(va["features"])
        # put the prob columns in the 0-5 class order
        full = np.zeros((len(prob), C.N_CLASSES))
        full[:, rf.classes_] = prob
        pred = full.argmax(1)
        ev = M.evaluate(va["y"], pred, va["subject"])

        cfg = {
            "model": "RandomForestClassifier",
            "input": "561 engineered features (as shipped)",
            "n_estimators": C.RF_N_TREES,
            "max_depth_cap": C.RF_MAX_DEPTH,
            "seed": seed,
            "manifest_sha256": m["manifest_sha256"],
            "n_train_windows": int(len(tr["y"])),
            "n_val_windows": int(len(va["y"])),
            "serialized_bytes": len(blob),
            "total_nodes": int(sum(e.tree_.node_count for e in rf.estimators_)),
            "max_depth_reached": int(max(e.tree_.max_depth for e in rf.estimators_)),
            "fit_seconds": fit_s,
            "sklearn_version": sklearn.__version__,
            "python": platform.python_version(),
        }
        M.save_json(run_dir / "config.json", cfg)
        M.save_json(run_dir / "val_metrics.json", ev)
        M.save_predictions(run_dir / "val_predictions.csv", va["y"], pred, va["subject"], full)
        print(f"RF seed {seed}: val macro-F1 {100 * ev['macro_f1']:.2f}, "
              f"acc {100 * ev['accuracy']:.2f}, {cfg['total_nodes']} nodes, "
              f"{cfg['serialized_bytes'] / 1024:.0f} KiB, fit {fit_s:.1f}s")
        summary.append({"seed": seed, "val_macro_f1": ev["macro_f1"],
                        "val_accuracy": ev["accuracy"]})

    M.save_json(out / "rf" / f"summary_seeds{'_'.join(map(str, args.seeds))}.json", summary)
    print("Done.")


if __name__ == "__main__":
    main()