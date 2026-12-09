# uci har

UCI HAR version of the project: participant splits, the evaluator, Rung A (small Conv1d) and a random forest baseline. Run everything from inside this folder.

## setup

```
pip install torch numpy scikit-learn matplotlib
python download_data.py
```

If the download fails, get the zip from the [UCI page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and unzip it so `data/UCI HAR Dataset/train/y_train.txt` exists.

## running it

```
python prepare_data.py                            # checks the data, makes splits for seeds 42/43/44, data plots
python smoke_test.py                              # quick check that loader, model and metrics work
python train_rung_a.py --seeds 42 --check-repro   # trains seed 42 twice to make sure it's reproducible
python train_rung_a.py --seeds 43 44
python train_rf.py                                # random forest on the 561 features
python summarize.py                               # validation table across seeds
```

The training scripts use validation data for their metrics. The fast-track runner
evaluates the official test participants after it locks the model artifacts and
evaluation settings.

## fast-track evaluation

With trained artifacts from the commands above:

```
python run_fast_track.py
```

Use `--baselines-dir` if you trained into a separate directory. The runner expects
the three split manifests and normalization files, three epoch-5 checkpoints and
histories, and three trusted random forest files produced by `train_rf.py`.

Results are written to `results/fast_track/`, with figures in
`figures/fast_track/`. The per-seed CSV records official-test accuracy,
macro-F1, inference size, and host CPU benchmarks. The detailed JSON includes
per-activity and per-participant metrics and participant bootstrap intervals.
The runner reuses saved official-test predictions when the configuration and
artifact hashes match. Use a separate `--out-dir` and `--fig-dir` for a changed run.

Classifier INT8 leaves both convolutions in FP32. The pruning sweep scores the
validation participants with no recovery training. The communication estimate
assumes 17 uploads per round and one four-byte scale per INT8 tensor.

## files

- `har_config.py` - seeds, class order, paths
- `har_data.py` - loading, checks, splits, normalization
- `har_metrics.py` - macro f1, per class/per person f1, bootstrap
- `har_model.py` - Rung A
- `har_plots.py` - plots
- results go in `results/`, plots in `figures/`

## notes

- Splits are by participant (4 of the 21 train people are validation), so no person is in more than one split.
- Normalization only uses the training people.
- The 561 features come pre-scaled by the dataset authors over the whole dataset, so mention that as a limitation.
