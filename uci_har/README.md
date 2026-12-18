# uci har

UCI HAR version of the project: participant splits, the evaluator, Rung A (small Conv1d), a random forest baseline, the centralized ladder, matched compression and federated learning. Run everything from inside this folder.

## setup

```
pip install torch numpy scikit-learn
python download_data.py
```

If the download fails, get the zip from the [UCI page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and unzip it so `data/UCI HAR Dataset/train/y_train.txt` exists.

## running it

```
python prepare_data.py                            # checks the data and makes splits for seeds 42/43/44
python smoke_test.py                              # quick check that loader, model and metrics work
python train_rung_a.py --seeds 42 --check-repro   # trains seed 42 twice to make sure it's reproducible
python train_rung_a.py --seeds 43 44
python train_rf.py                                # random forest on the 561 features
python summarize.py                               # validation table across seeds
```

The training scripts use validation data for their metrics. The fast-track runner
evaluates the official test participants after it locks the model artifacts and
evaluation settings.

## Generating figures separately

Data preparation, training and evaluation save results without importing
Matplotlib. Run the figure command from `uci_har/` whenever you need PNGs.
It reads saved results without loading model checkpoints or scoring test data.

```powershell
pip install matplotlib
python create_figures.py                          # all figures for a completed study
python create_figures.py --only data               # after data preparation
python create_figures.py --only rung_a --seeds 42  # after one baseline run
python create_figures.py --only ladder_curves      # before ladder test evaluation
python create_figures.py --only ladder fast_track compression federated
```

Only `data` reads the raw dataset. It uses the first requested seed for split
plots. The `data` and `rung_a` groups also produce their copies in
`figures/fast_track/`. The `ladder` group draws the confusion matrices and
activity scores. Compression plots use the saved ladder summary for comparison.
Use `--results-dir` and `--fig-dir` to change the input and output roots.
For individual experiment directories use `--fast-dir` or `--fed-dir`.

## fast-track evaluation

With trained artifacts from the commands above:

```
python run_fast_track.py
```

Use `--baselines-dir` if you trained into a separate directory. The runner expects
the three split manifests and normalization files, three epoch-5 checkpoints
and three trusted random forest files produced by `train_rf.py`.

Results are written to `results/fast_track/`. The per-seed CSV records official-test accuracy,
macro-F1, inference size, and host CPU benchmarks. The detailed JSON includes
per-activity and per-participant metrics and participant bootstrap intervals.
The runner reuses saved official-test predictions when the configuration and
artifact hashes match. Use a separate `--out-dir` for a changed run.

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

## Matched compression

Use the three locked Rung C checkpoints from the ladder. From this folder run

```powershell
python train_compression.py
python evaluate_compression.py
python evaluate_compression.py --evaluate
python -m unittest discover -s tests -v
```

Training checks the split, normalization and source checkpoint hashes. It
exports four models for each seed in `results/compression/seed<seed>/`.

| Model | Starting point | Comparison |
|---|---|---|
| Base | Original Rung C | Reuse official predictions, remeasure host costs |
| Classifier INT8 | Same checkpoint, dynamic oneDNN linear layer | Base |
| Dense continuation | Same checkpoint, 20 more epochs | Recovery control |
| One-shot pruning | Remove channels before 20 more epochs | Dense continuation |

The INT8 export keeps FP32 convolutions. Parameter and MAC counts describe
the logical network. Serialized bytes include inference metadata. Predictions
use the ladder batch size of 512. Dynamic activation scales can depend on the
batch. Timing and RAM use batch size one.

The fixed 62.5% keep ratio leaves 20, 40 and 60 channels. Rank within each
layer by absolute BatchNorm scale, break ties by index, and slice convolution
inputs and outputs, BatchNorm state and classifier columns. Compare the compact
model against zeroed BatchNorm outputs on all validation windows before
recovery (maximum absolute logit difference 1e-5).

Both recovery runs reset AdamW, use the same seeded batch order, batch size
64, weight decay 0.05 and label smoothing 0.1. The cosine schedule uses
0.0005 in epoch 1 and 0.00005 in epoch 20. Only the last epoch is tested.
The default evaluation command verifies paired update counts and learning
rates and writes the lock. The evaluation flag scores new exports once and
reuses cached predictions on subsequent runs. Keep the lock and outputs
together. The local inference files are excluded from Git.

The benchmark uses one CPU thread, 20 warmups, 100 timed forwards and
500 forwards per fresh RAM worker. Peak RSS includes the Python runtime.
The plots use archived ladder references for A and B. The forest has a
storage measurement only. These host results cannot establish device RAM
requirements or superiority over a narrower CNN trained from scratch.

The pruning target requires at least 25% savings in both parameters and
bytes for each seed and a mean paired macro-F1 change of at least -1 point.
This descriptive threshold does not establish statistical equivalence.
The classifier-only comparison has no parameter reduction requirement.

Across seeds 42–44, one-shot pruning met the target with 51.55% fewer
serialized bytes and 53.13% fewer parameters. Mean test macro-F1 was
92.57% versus 92.33% for matched dense continuation. Paired changes ranged
from -0.43 to +1.26 points. Peak process RSS changed by only 0.23 MiB.
Classifier INT8 saved 21.37% in bytes and increased peak RSS by 4.87 MiB
relative to the original Rung C.

The original seed-42 FP32 timing had a 27.19 ms p95 spike. The independent
[interleaved check](results/compression/interleaved_latency.csv) rotates
model order on synthetic inputs with 20 warmups and 100 timed calls per
model. Run `python evaluate_compression.py --check-latency` to refresh
only this timing experiment without scoring the test set. INT8 was slower
than FP32 on all three seeds in that check. Treat absolute timings as
host-dependent.

- [Summary](results/compression/summary.csv) and [per-seed metrics](results/compression/per_seed.csv)
  use fractions for scores and savings. Latencies are in ms and RAM in MiB.
- [Paired differences](results/compression/paired.csv) use percentage points
  with 95% participant bootstrap intervals for each seed.
- [Validation recovery](results/compression/recovery.csv) includes epoch zero
  and all 20 epochs. [Figures](figures/compression/) highlight epochs 2, 10
  and 20 and compare test macro-F1 against storage and peak RAM.

## Federated learning

Each of the 17 training participants of a seed is one client. The 4 validation
participants stay on the server and the 9 test participants are only scored once
per locked configuration. All runs train the shared B/C architecture from scratch.

```powershell
python federated_har.py --phase lr                  # natural clients, lr 0.01 and 0.03, validation only
python federated_har.py --phase final               # locks the lr, runs all three experiments, scores test
python create_figures.py --only federated           # convergence and communication figures
```

| Experiment | Clients | Upload | Download |
|---|---|---|---|
| Natural | One participant per client | FP32 | FP32 |
| IID | Same windows shuffled into 17 clients | FP32 | FP32 |
| INT8 | One participant per client | INT8 deltas | FP32 |

All 17 clients take part every round for 30 rounds, with one local epoch of SGD
(momentum 0.9, batch 64) and sample-weighted FedAvg. The learning rate 0.01 was
selected over 0.03 on validation before the test split was scored.

Across seeds 42–44, natural clients reached 89.42% ± 0.90% test macro-F1,
3.33 points below centralized Rung C. The IID control reached 90.46% ± 0.62%,
a paired gain of 1.05 points over natural clients. INT8 uploads matched FP32
(89.41% ± 0.91%) while cutting uploads by 75% (120.24 to 30.11 MiB) and total
traffic by 37.5%. Device tiers and dropouts are not simulated here.

- [Summary](results/federated/summary.csv) and [per-seed results](results/federated/per_seed.csv)
  report test macro-F1 in percent, paired differences against natural clients,
  and upload, download and total MiB.
- [Per-participant scores](results/federated/per_participant.csv) average each
  test participant over seeds. Each run folder holds its config, round history,
  client window and activity counts, and test predictions. [Figures](figures/federated/)
  show validation convergence and communication.

### Federated reproducibility

From `uci_har/`, audit the published 30-round results with the prepared dataset
and original manifests. This command is read-only for the experiment outputs.

```powershell
python federated_har.py --phase verify
python -m unittest discover -s tests -v
```

The published lock predates checkpoint hashes. Verification checks the saved
configurations, participant and label order, round histories, payload totals,
metrics and participant bootstrap intervals against the prediction CSVs. It
cannot authenticate the original weights. The runner refuses to replace that
lock. Preserve the published files together.

For a new run choose a fresh directory. Use the same options across phases.

```powershell
python federated_har.py --phase lr --out-dir results/fed_repeat
python federated_har.py --phase final --out-dir results/fed_repeat
python create_figures.py --only federated --fed-dir results/fed_repeat --fig-dir figures/repeat
```

The final phase writes `per_seed.csv`, `summary.csv` and `per_participant.csv`.
The separate figure command above writes to `figures/repeat/federated/`.

The search compares natural FP32 learning rates 0.01 and 0.03 by mean last-round
validation macro-F1 over seeds 42–44. Ties favor the first supplied rate.
The final phase checks the selected trials, reuses their weights and trains
IID FP32 and natural INT8 from the same seeded initialization. Each round
assumes all 17 clients participate. Local SGD resets momentum state at each
client call. FedAvg weights floating deltas, including BatchNorm running
statistics, by sample count and takes the maximum batch counter.

Uploads include a four-byte scale per quantized floating tensor. Integer
buffers keep their original width. Downloads remain FP32. New CSVs label
simulated payloads in MiB (2²⁰ bytes). The published `_MB` columns also use
this divisor. The final table generator accepts either spelling.

The versioned lock binds settings, normalized split data, configurations and
checkpoint hashes before test inference. Repeating the final command checks
the saved files and reuses matching predictions. Keep the local `model.pt`
files and original environment for this replay. If validation fails, restore
the matching files or start in another directory. Avoid removing a lock to
force reuse. The optional `--quick` run uses two rounds and seed 42, including
test scoring, so keep it separate from the main study.

## Final tables

```powershell
python make_final_tables.py
```

Reads the ladder, compression and federated summaries and writes
[master results](results/final/master_results.csv) and a
[claims table](results/final/claims_table.csv). No training is run.

## files

- `har_config.py` - seeds, class order, paths
- `har_data.py` - loading, checks, splits, normalization
- `har_metrics.py` - macro f1, per class/per person f1, bootstrap
- `har_model.py` - Rung A and shared B/C CNN
- `create_figures.py` - standalone command for rendering saved results
- `har_plots.py` - Matplotlib chart definitions and styling
- `federated_har.py` - federated learning (natural, iid, int8 uploads)
- `make_final_tables.py` - master results and claims table
- results go in `results/`, plots in `figures/`

## notes

- Splits are by participant (4 of the 21 train people are validation), so no person is in more than one split.
- Normalization only uses the training people.
- The 561 features come pre-scaled by the dataset authors over the whole dataset, so mention that as a limitation.
- Federated clients are idealized (all 17 finish every round), and communication is counted from payload size, not real network traffic.