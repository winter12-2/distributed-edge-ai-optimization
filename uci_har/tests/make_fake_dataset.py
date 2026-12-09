"""Write a small FAKE dataset in the exact UCI HAR file layout, for testing the
pipeline without the real data. Not for results.

    python tests/make_fake_dataset.py tests/fake_data
"""
import sys
from pathlib import Path

import numpy as np

CHANNELS = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y",
            "body_gyro_z", "total_acc_x", "total_acc_y", "total_acc_z"]
TRAIN_IDS = [1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30]
TEST_IDS = [2, 4, 9, 10, 12, 13, 18, 20, 24]


def make(root: Path, split: str, ids, rng, per_class=12):
    d = root / "UCI HAR Dataset" / split
    (d / "Inertial Signals").mkdir(parents=True, exist_ok=True)
    t = np.arange(128) / 50
    X, F, Y, S = [], [], [], []
    for s in ids:
        offset = rng.normal(0, 0.3)               # per-participant shift
        for c in range(6):
            for _ in range(per_class):
                freq = 0.5 + 0.6 * c
                w = np.stack([np.sin(2 * np.pi * freq * t + k) * (0.2 + 0.1 * c)
                              for k in range(9)]) + offset
                w += rng.normal(0, 0.3, w.shape)
                X.append(w)
                F.append(np.tanh(rng.normal(c / 3, 1.0, 561)))
                Y.append(c + 1)
                S.append(s)
    X = np.array(X)
    for i, ch in enumerate(CHANNELS):
        np.savetxt(d / "Inertial Signals" / f"{ch}_{split}.txt", X[:, i], fmt="%.7e")
    np.savetxt(d / f"X_{split}.txt", np.array(F), fmt="%.7e")
    np.savetxt(d / f"y_{split}.txt", np.array(Y), fmt="%d")
    np.savetxt(d / f"subject_{split}.txt", np.array(S), fmt="%d")


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fake_data")
    rng = np.random.default_rng(0)
    make(root, "train", TRAIN_IDS, rng)
    make(root, "test", TEST_IDS, rng)
    print(f"Fake dataset written to {root / 'UCI HAR Dataset'}")
