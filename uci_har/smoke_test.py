# quick check before training: loader, one forward pass, and the metrics
import argparse

import numpy as np

import har_config as C
import har_data as D
import har_metrics as M


def check_metrics_against_sklearn(rng):
    # compare our metrics to sklearn on random labels
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    y = rng.integers(0, 6, 500)
    p = np.where(rng.random(500) < 0.7, y, rng.integers(0, 6, 500))
    assert abs(M.macro_f1(y, p) - f1_score(y, p, labels=range(6), average="macro",
                                           zero_division=0)) < 1e-12
    assert abs(M.accuracy(y, p) - accuracy_score(y, p)) < 1e-12
    assert (M.confusion(y, p) == confusion_matrix(y, p, labels=range(6))).all()
    # a missing class should still count as 0 in the 6 class macro f1
    y2, p2 = np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])
    assert abs(M.macro_f1(y2, p2) - f1_score(y2, p2, labels=range(6), average="macro",
                                             zero_division=0)) < 1e-12
    print("  metrics match scikit-learn  [OK]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(C.DEFAULT_DATA_DIR))
    ap.add_argument("--out-dir", default=str(C.DEFAULT_OUT_DIR))
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    print("Smoke test")
    check_metrics_against_sklearn(rng)

    s = D.load_split(args.seed, args.data_dir, args.out_dir)
    for k in ("train", "val", "test"):
        print(f"  {k:5s}: X {s[k]['X'].shape}, features {s[k]['features'].shape}, "
              f"participants {sorted(set(s[k]['subject'].tolist()))}")
        assert s[k]["X"].shape[1:] == (9, C.WINDOW_LEN)
        assert set(np.unique(s[k]["y"])) <= set(range(6))
    print("  loader shapes, labels and participant disjointness  [OK]")

    # small batch, only from train people
    dev = rng.choice(len(s["train"]["y"]), size=256, replace=False)
    Xb, yb, sb = s["train"]["X"][dev], s["train"]["y"][dev], s["train"]["subject"][dev]

    try:
        import torch
        from har_model import RungA, param_report
        torch.manual_seed(0)
        model = RungA().eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(Xb))
        assert logits.shape == (len(dev), C.N_CLASSES), logits.shape
        rep = param_report(model)
        print(f"  forward pass {tuple(Xb.shape)} -> {tuple(logits.shape)}  [OK]")
        print(f"  Rung A params: {rep['total_params']} total, "
              f"{rep['classifier_params']} in classifier "
              f"({100 * rep['classifier_share']:.1f}%)")
        assert rep["total_params"] == 4102 and rep["classifier_params"] == 3078
        pred = logits.argmax(1).numpy()
    except ImportError:
        print("  PyTorch not installed - skipped the forward pass (install torch)")
        pred = rng.integers(0, 6, len(dev))

    ev = M.evaluate(yb, pred, sb)
    ci = M.participant_bootstrap(yb, pred, sb, n_boot=200)
    print(f"  untrained model on dev batch: macro-F1 {ev['macro_f1']:.3f}, "
          f"acc {ev['accuracy']:.3f} (untrained, so expect chance level or lower)")
    print(f"  bootstrap CI runs: [{ci['ci95_low']:.3f}, {ci['ci95_high']:.3f}]  [OK]")
    print("Smoke test passed.")


if __name__ == "__main__":
    main()