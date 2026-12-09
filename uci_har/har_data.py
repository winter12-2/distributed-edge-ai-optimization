# step 1 - loading, checking, splitting by participant and normalizing uci har
# main one to use is load_split(seed), gives train for that seed
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import har_config as C


#reading the files
def find_data_dir(data_dir: str | Path) -> Path:
    # works if you give it the dataset folder or a folder that has it inside
    data_dir = Path(data_dir)
    if (data_dir / "train" / "y_train.txt").exists():
        return data_dir
    hits = list(data_dir.rglob("y_train.txt"))
    for h in hits:
        root = h.parent.parent
        if (root / "test" / "y_test.txt").exists():
            return root
    raise FileNotFoundError(
        f"Could not find the UCI HAR Dataset under {data_dir}. "
        "Run download_data.py or unzip the dataset there."
    )


def _read_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float32)


def _read_int(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.int64).reshape(-1)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_pool(root: Path, split: str) -> dict:
    # reads either train or test
    d = root / split
    sig = d / "Inertial Signals"
    X = np.stack(
        [_read_matrix(sig / f"{ch}_{split}.txt") for ch in C.CHANNELS], axis=1
    )  # [N, 9, 128]
    y_raw = _read_int(d / f"y_{split}.txt")
    subject = _read_int(d / f"subject_{split}.txt")
    feats = _read_matrix(d / f"X_{split}.txt")
    if feats.ndim == 1:
        feats = feats[None, :]
    return {
        "X": X.astype(np.float32),
        "y": (y_raw - 1).astype(np.int64),  # 1..6 -> 0..5
        "y_raw": y_raw,
        "subject": subject,
        "features": feats.astype(np.float32),
    }


def load_raw(data_dir: str | Path = C.DEFAULT_DATA_DIR,
             use_cache: bool = True) -> dict:
    # loads train + test (not normalized). saves an npz cache in the data folder
    # so the next runs are faster
    root = find_data_dir(data_dir)
    cache = None
    if use_cache:
        cache = root / "_raw_cache.npz"
        if cache.exists():
            z = np.load(cache)
            out = {}
            for split in ("train", "test"):
                out[split] = {k: z[f"{split}_{k}"] for k in
                              ("X", "y", "y_raw", "subject", "features")}
            out["root"] = str(root)
            return out
    out = {"train": _read_pool(root, "train"), "test": _read_pool(root, "test"),
           "root": str(root)}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **{f"{s}_{k}": v
                                      for s in ("train", "test")
                                      for k, v in out[s].items()})
    return out


def dataset_fingerprint(data_dir: str | Path) -> dict:
    # hashes of the label/subject files, saved in the manifests
    root = find_data_dir(data_dir)
    files = ["train/y_train.txt", "train/subject_train.txt",
             "test/y_test.txt", "test/subject_test.txt"]
    return {f: _sha256_file(root / f) for f in files}


#step 1.1 checking the data
def verify_dataset(raw: dict, expect_official: bool = True) -> dict:
    # checks counts, shapes, labels and that train/test dont share people
    # crashes with an assert if something is off
    tr, te = raw["train"], raw["test"]
    tr_subj = sorted(set(tr["subject"].tolist()))
    te_subj = sorted(set(te["subject"].tolist()))
    report = {
        "train_windows": int(len(tr["y"])),
        "test_windows": int(len(te["y"])),
        "train_participants": len(tr_subj),
        "test_participants": len(te_subj),
        "train_participant_ids": tr_subj,
        "test_participant_ids": te_subj,
        "window_shape": list(tr["X"].shape[1:]),
        "n_features": int(tr["features"].shape[1]),
        "labels_raw": sorted(set(tr["y_raw"].tolist()) | set(te["y_raw"].tolist())),
    }

    # no person in both train and test
    overlap = set(tr_subj) & set(te_subj)
    assert not overlap, f"Train/test participant overlap: {sorted(overlap)}"

    # shapes + labels
    assert tuple(tr["X"].shape[1:]) == (9, C.WINDOW_LEN), tr["X"].shape
    assert tuple(te["X"].shape[1:]) == (9, C.WINDOW_LEN), te["X"].shape
    assert report["labels_raw"] == [1, 2, 3, 4, 5, 6], report["labels_raw"]

    # same number of rows everywhere (features line up with labels by row)
    for name, pool in (("train", tr), ("test", te)):
        n = len(pool["y"])
        assert len(pool["subject"]) == n, f"{name}: subject rows != label rows"
        assert len(pool["X"]) == n, f"{name}: inertial rows != label rows"
        assert len(pool["features"]) == n, f"{name}: feature rows != label rows"
        assert np.isfinite(pool["X"]).all(), f"{name}: non-finite inertial values"
        assert np.isfinite(pool["features"]).all(), f"{name}: non-finite features"

    # total_acc - body_acc is basically gravity, so it should be pretty flat
    grav = tr["X"][:, 6:9, :] - tr["X"][:, 0:3, :]
    report["gravity_within_window_std_median"] = float(np.median(grav.std(axis=2)))

    if expect_official:
        for k in ("train_windows", "test_windows", "train_participants",
                  "test_participants", "n_features"):
            assert report[k] == C.EXPECTED[k], (
                f"{k}: got {report[k]}, expected {C.EXPECTED[k]}")
    report["passed"] = True
    return report


#step 1.3 split manifests
def assert_disjoint(manifest: dict) -> None:
    # makes sure no person is in more than one of train/val/test
    # call this in every training script
    tr = set(manifest["train_participants"])
    va = set(manifest["val_participants"])
    te = set(manifest["test_participants"])
    assert not (tr & va), f"train/val overlap: {sorted(tr & va)}"
    assert not (tr & te), f"train/test overlap: {sorted(tr & te)}"
    assert not (va & te), f"val/test overlap: {sorted(va & te)}"


def manifest_path(out_dir: str | Path, seed: int) -> Path:
    return Path(out_dir) / "manifests" / f"manifest_seed{seed}.json"


def make_manifest(raw: dict, seed: int, out_dir: str | Path,
                  fingerprint: dict | None = None) -> dict:
    # picks 4 of the 21 train people as validation for this seed
    pool = sorted(set(raw["train"]["subject"].tolist()))
    test = sorted(set(raw["test"]["subject"].tolist()))
    rng = np.random.default_rng(seed)
    val = sorted(int(s) for s in rng.choice(pool, size=C.N_VAL_PARTICIPANTS,
                                            replace=False))
    train = [int(s) for s in pool if s not in val]

    subj = raw["train"]["subject"]
    manifest = {
        "seed": seed,
        "train_participants": train,
        "val_participants": val,
        "test_participants": [int(s) for s in test],
        "n_train_windows": int(np.isin(subj, train).sum()),
        "n_val_windows": int(np.isin(subj, val).sum()),
        "n_test_windows": int(len(raw["test"]["subject"])),
        "dataset_fingerprint": fingerprint or {},
    }
    assert_disjoint(manifest)

    path = manifest_path(out_dir, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True)
    path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    path.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    manifest["manifest_sha256"] = digest
    return manifest


def read_manifest(out_dir: str | Path, seed: int, check_hash: bool = True) -> dict:
    path = manifest_path(out_dir, seed)
    text = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if check_hash:
        saved = path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
        assert saved == digest, f"Manifest {path.name} changed since it was made"
    m = json.loads(text)
    m["manifest_sha256"] = digest
    assert_disjoint(m)
    return m


#step 1.4 normalization (only from train people)
def norm_path(out_dir: str | Path, seed: int) -> Path:
    return Path(out_dir) / "manifests" / f"norm_seed{seed}.json"


def fit_normalization(raw: dict, manifest: dict, out_dir: str | Path) -> dict:
    subj = raw["train"]["subject"]
    mask = np.isin(subj, manifest["train_participants"])
    X = raw["train"]["X"][mask].astype(np.float64)        # [n, 9, 128]
    mean = X.mean(axis=(0, 2))
    std = X.std(axis=(0, 2))
    std = np.where(std < 1e-8, 1.0, std)
    stats = {
        "seed": manifest["seed"],
        "fit_on": "train_participants",
        "manifest_sha256": manifest["manifest_sha256"],
        "channels": C.CHANNELS,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    p = norm_path(out_dir, manifest["seed"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def apply_normalization(X: np.ndarray, stats: dict) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float32)[None, :, None]
    std = np.asarray(stats["std"], dtype=np.float32)[None, :, None]
    return ((X - mean) / std).astype(np.float32)


#get everything for one seed
def load_split(seed: int,
               data_dir: str | Path = C.DEFAULT_DATA_DIR,
               out_dir: str | Path = C.DEFAULT_OUT_DIR,
               normalize: bool = True,
               raw: dict | None = None) -> dict:
    # returns train/val/test with X, features, y, subject for this seed
    # need to run prepare_data.py first. X gets normalized with the train stats,
    # features are left as is (rf doesnt need scaling)
    manifest = read_manifest(out_dir, seed)
    if raw is None:
        raw = load_raw(data_dir)
    stats = json.loads(norm_path(out_dir, seed).read_text(encoding="utf-8"))
    assert stats["manifest_sha256"] == manifest["manifest_sha256"], \
        "Normalization stats do not belong to this manifest"

    tr = raw["train"]
    out = {"manifest": manifest, "norm": stats}
    for name, pool, ids in (
        ("train", tr, manifest["train_participants"]),
        ("val", tr, manifest["val_participants"]),
        ("test", raw["test"], manifest["test_participants"]),
    ):
        mask = np.isin(pool["subject"], ids)
        X = pool["X"][mask]
        out[name] = {
            "X": apply_normalization(X, stats) if normalize else X.copy(),
            "features": pool["features"][mask],
            "y": pool["y"][mask],
            "subject": pool["subject"][mask],
        }
    # check again on the actual data not just the manifest
    s_tr, s_va, s_te = (set(out[k]["subject"].tolist()) for k in ("train", "val", "test"))
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)
    return out