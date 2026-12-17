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

## Centralized ladder

From this folder, use the prepared manifests, normalization files and existing
fast-track baseline outputs. The ladder uses the original participant splits
and keeps its outputs separate. The first command is an optional smoke run.

```powershell
python train_ladder.py --seeds 42 --candidates B
python train_ladder.py
python evaluate_ladder.py
python evaluate_ladder.py --evaluate
python -m unittest discover -s tests -v
```

The trainer checks the saved checkpoint against the original validation logits.
It reuses completed runs with matching settings and checkpoint hashes. Each run
has a config, epoch history, validation metrics and a local `model.pt` state dict
under `results/ladder/<candidate>/seed<seed>/`. Load it with
`train_ladder.reload_model(folder)` using a pathlib Path. Git excludes weights.

B and C share three padded width-5 convolutions (32, 64, 96 channels), each
with BatchNorm and ReLU. Two max pools reduce 128 samples to 32 before the
linear head. B uses A's five-epoch Adam recipe. C uses AdamW with weight decay
0.05, smoothing 0.1 and OneCycleLR per update over 40 epochs. Both use batches
of 64, cross-entropy and final-epoch checkpoints.

The evaluator selects between peak rates 0.001 and 0.003 by mean final
validation macro-F1 over seeds 42, 43 and 44, breaking ties toward 0.001.
It selects C for compression only if the mean paired C minus B validation gain
exceeds the sample SD of the three gains. Otherwise it selects B. This is a
stopping rule. C stays the centralized reference for federated experiments.

The default evaluation command writes `results/ladder/evaluation_lock.json`
with the decision and hashes. The `--evaluate` flag also scores B and the
selected C on the official test split, reuses A and forest results, and measures
host resources. Repeat calls reuse locked predictions and benchmark records.
Keep the lock together with its cached results.

- [Summary](results/ladder/summary.csv) reports means and sample SDs across seeds.
  Scores are fractions. Resource columns use mean serialized bytes, median
  and p95 latency in milliseconds averaged over seeds, and mean peak process
  RSS in MiB. Forest latency and RAM are unmeasured.
- [Per-seed scores](results/ladder/per_seed.csv) include activity F1.
  [Paired differences](results/ladder/paired.csv) use percentage points and
  95% test intervals from 1,000 matched participant bootstrap samples.
- [Detailed results](results/ladder/test_details.json) include per-participant
  scores and confusion counts. [Figures](figures/ladder/) include training
  curves, mean per-activity F1 and row-normalized confusion matrices.

## files

- `har_config.py` - seeds, class order, paths
- `har_data.py` - loading, checks, splits, normalization
- `har_metrics.py` - macro f1, per class/per person f1, bootstrap
- `har_model.py` - Rung A and shared B/C CNN
- `har_plots.py` - plots
- results go in `results/`, plots in `figures/`

## notes

- Splits are by participant (4 of the 21 train people are validation), so no person is in more than one split.
- Normalization only uses the training people.
- The 561 features come pre-scaled by the dataset authors over the whole dataset, so mention that as a limitation.
