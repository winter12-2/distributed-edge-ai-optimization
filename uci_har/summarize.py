# validation summary across seeds for rung a and the rf
# prints mean +/- sd and the per seed difference, saves validation_summary.csv
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import har_config as C


def load(out, method, seed):
    # val metrics for one model + seed, None if it hasnt been run
    p = out / method / f"seed{seed}" / "val_metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(C.DEFAULT_OUT_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    args = ap.parse_args()
    out = Path(args.out_dir)

    rows = []
    for seed in args.seeds:
        for method in ("rung_a", "rf"):
            ev = load(out, method, seed)
            if ev:
                rows.append({"method": method, "seed": seed,
                             "val_macro_f1": ev["macro_f1"], "val_accuracy": ev["accuracy"],
                             **{f"f1_{k}": v for k, v in ev["per_class_f1"].items()}})
    if not rows:
        print("No results yet.")
        return

    with open(out / "validation_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'method':8s} {'seeds':>6s} {'val macro-F1 (%)':>20s} {'val acc (%)':>16s}")
    for method in ("rung_a", "rf"):
        r = [x for x in rows if x["method"] == method]
        if not r:
            continue
        f1 = 100 * np.array([x["val_macro_f1"] for x in r])
        acc = 100 * np.array([x["val_accuracy"] for x in r])
        sd = lambda a: a.std(ddof=1) if len(a) > 1 else float("nan")
        print(f"{method:8s} {len(r):6d} {f1.mean():12.2f} +/- {sd(f1):4.2f} "
              f"{acc.mean():9.2f} +/- {sd(acc):4.2f}")

    print("\nPaired difference per seed (Rung A - RF), validation macro-F1:")
    for seed in args.seeds:
        a, b = load(out, "rung_a", seed), load(out, "rf", seed)
        if a and b:
            print(f"  seed {seed}: {100 * (a['macro_f1'] - b['macro_f1']):+.2f} points")
    print("\nNote: each seed uses different validation participants, so per-seed "
          "numbers vary partly because of who is in validation.")


if __name__ == "__main__":
    main()