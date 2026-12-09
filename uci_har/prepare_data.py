import argparse
import json
from pathlib import Path

import har_config as C
import har_data as D
import har_plots as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(C.DEFAULT_DATA_DIR))
    ap.add_argument("--out-dir", default=str(C.DEFAULT_OUT_DIR))
    ap.add_argument("--fig-dir", default=str(C.DEFAULT_FIG_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--no-expect-official", action="store_true",
                    help="Skip the official-count check (only for test data).")
    args = ap.parse_args()
    out = Path(args.out_dir)

    print("Loading UCI HAR ...")
    raw = D.load_raw(args.data_dir)
    print(f"  dataset folder: {raw['root']}")

    # check the data
    report = D.verify_dataset(raw, expect_official=not args.no_expect_official)
    fp = D.dataset_fingerprint(args.data_dir)
    report["dataset_fingerprint"] = fp
    (out).mkdir(parents=True, exist_ok=True)
    (out / "data_checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  train pool: {report['train_windows']} windows, "
          f"{report['train_participants']} participants")
    print(f"  test pool:  {report['test_windows']} windows, "
          f"{report['test_participants']} participants")
    print(f"  window shape {report['window_shape']}, {report['n_features']} engineered features")
    print("  train/test participant overlap: none  [OK]")

    # manifest and normalization for each seed
    for seed in args.seeds:
        m = D.make_manifest(raw, seed, out, fingerprint=fp)
        D.fit_normalization(raw, m, out)
        print(f"  seed {seed}: val participants {m['val_participants']}, "
              f"{m['n_train_windows']} train / {m['n_val_windows']} val / "
              f"{m['n_test_windows']} test windows, sha256 {m['manifest_sha256'][:12]}")

    # load one split back to make sure the hash and split checks pass
    s = D.load_split(args.seeds[0], args.data_dir, out, raw=raw)
    print(f"  reload check (seed {args.seeds[0]}): train X {s['train']['X'].shape}, "
          f"normalized train channel means ~0: "
          f"{abs(s['train']['X'].mean(axis=(0, 2))).max():.1e}")

    # data plots (using the seed 42 split)
    fig_dir = Path(args.fig_dir)
    m0 = D.read_manifest(out, args.seeds[0])
    P.class_counts_by_split(raw, m0, fig_dir / "data_class_counts_by_split.png")
    P.windows_by_participant(raw, m0, fig_dir / "data_windows_by_participant.png")
    P.example_windows(raw, fig_dir / "data_example_windows.png")
    print(f"  figures written to {fig_dir}")
    print("Step 1 done.")


if __name__ == "__main__":
    main()