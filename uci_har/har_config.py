# shared settings for uci har
from pathlib import Path

SEEDS = [42, 43, 44]
N_VAL_PARTICIPANTS = 4

# class order, keep this the same everywhere
CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]
N_CLASSES = len(CLASS_NAMES)

# 9 channels in this order -> X is [N, 9, 128]
CHANNELS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
WINDOW_LEN = 128          # samples per window
SAMPLE_RATE_HZ = 50       # so each window is 2.56s

# counts the official dataset should have
EXPECTED = {
    "train_windows": 7352,
    "test_windows": 2947,
    "train_participants": 21,
    "test_participants": 9,
    "n_features": 561,
}

# folders, same setup as cifar10 (data, results, figures)
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "data" / "UCI HAR Dataset"
DEFAULT_OUT_DIR = SCRIPT_DIR / "results"
DEFAULT_FIG_DIR = SCRIPT_DIR / "figures"

# fixed seed for the bootstrap so all models get the same resamples
BOOTSTRAP_SEED = 2026
N_BOOTSTRAP = 1000

# random forest settings, depth cap picked before training
RF_N_TREES = 100
RF_MAX_DEPTH = 20