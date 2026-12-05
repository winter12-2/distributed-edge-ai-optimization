# Distributed Edge AI Optimization

CNN compression and federated communication experiments, separated by dataset.

## Layout

```text
mnist/
    baseline_mnist.py
    experiments/compression.py
    federated_simulation.py
    notebooks/
    plots_analysis/
    data/
    models/
    results/
cifar10/
    baseline_cifar10.py
    experiments/compression.py
    federated_simulation.py
    run_federated.py
    run_everything.py
    analyze_results.py
    plot_update2.py
    notebooks/
    plots_analysis/
    data/
    models/
    results/
run_everything.py
report_results.py
requirements.txt
```

The root runner trains the MNIST baseline, then runs compression and
federated experiments. Git
tracks published dataset figures in `plots_analysis/` and the metric JSONs
explicitly listed in `.gitignore`. Generated data, checkpoints, federated
results, and follow-up figures under `results/followup/` are ignored.

## Run

From the repository root using the existing Windows environment:

```powershell
# Tuned CIFAR-10 baseline (40 epochs)
.\venv\Scripts\python.exe cifar10\baseline_cifar10.py --tuned --seed 42

# Tuned baseline with RandomErasing
.\venv\Scripts\python.exe cifar10\baseline_cifar10.py --tuned --random-erasing --seed 42

# Tuned CIFAR-10 channel pruning with a two-epoch recovery pilot
.\venv\Scripts\python.exe cifar10\prune_tuned.py --epochs 2 --unstructured 0.60

# Tuned CIFAR-10 optimization suite
.\venv\Scripts\python.exe cifar10\prune_tuned.py --epochs 2 --unstructured 0.30 0.60 --run-tag tuned_suite

# Full recovery comparison at the 25% size target
.\venv\Scripts\python.exe cifar10\prune_tuned.py --epochs 20 --targets 0.25

# Five-epoch CIFAR-10 reference
.\venv\Scripts\python.exe cifar10\baseline_cifar10.py --improved --seed 42

# Original CIFAR-10 baseline
.\venv\Scripts\python.exe cifar10\baseline_cifar10.py

# CIFAR-10 compression, federated experiments, and graphs from the saved tuned baseline
.\venv\Scripts\python.exe cifar10\run_everything.py

# Retrain the tuned baseline before running the CIFAR-10 pipeline
.\venv\Scripts\python.exe cifar10\run_everything.py --train-baseline

# Regenerate CIFAR-10 dataset analysis graphs from saved results
.\venv\Scripts\python.exe report_results.py dataset cifar10

# CIFAR-10 non-IID and heterogeneous-client federated experiments (Update 2)
.\venv\Scripts\python.exe cifar10\run_federated.py partitions --preset all --data-fraction 0.1 --rounds 10

# Quick check that the federated experiments run (a few minutes)
.\venv\Scripts\python.exe cifar10\run_federated.py partitions --preset all --quick

# Graphs for both CIFAR-10 federated suites
.\venv\Scripts\python.exe report_results.py federated

# Compare FedProx and hardware-aware client selection
.\venv\Scripts\python.exe cifar10\run_federated.py client-selection --only fedprox hardware_selection fedprox_hardware_selection

# Full MNIST pipeline, including baseline retraining
.\venv\Scripts\python.exe run_everything.py

# A single MNIST experiment
.\venv\Scripts\python.exe mnist\experiments\compression.py quantize
```

Both dataset compression scripts accept `quantize`, `prune`, and
`prune_int8`. The federated `partitions` suite accepts named presets such as
`non_iid_fedavg` and `non_iid_heterogeneous_int8` through `--preset`.

Open MNIST notebooks with `mnist/notebooks/` as the notebook working directory.
The results notebooks use the same plot functions as `report_results.py`.
Use `report_results.py dataset mnist` for a report from saved MNIST outputs.

## Multi-seed, federated, and inference RAM follow-ups

Run these commands in PowerShell from the repository root. Run them in order
so that CPU training does not compete with the inference RAM benchmark.

```powershell
# 1. Compare the baseline, classifier INT8, and 30% structured pruning per dataset.
.\venv\Scripts\python.exe followup_experiments.py seeds --seeds 42 43 44

# 2. Train a centralised reference and run three federated comparisons.
.\venv\Scripts\python.exe followup_experiments.py federated --rounds 30

# 3. Profile saved baseline and compressed checkpoints in isolated CPU processes.
.\venv\Scripts\python.exe measure_inference_ram.py
```

The seed sweep writes each checkpoint under `results/followup/seeds/`, along
with per-seed test accuracies, means, and sample standard deviations. It
reuses the existing tuned CIFAR-10 baseline when its saved metadata matches
the seed and recipe. MNIST needs a fresh seed-42 run because the old MNIST
baseline has no recorded seed. Each pruning run fine-tunes for two epochs.
MNIST uses channel masks and CIFAR-10 physically removes channels.

The federated pilot uses all 50,000 training images and starts the improved
CNN from the same seed as its separately trained centralised reference.
Clients train with an SGD learning rate of 0.03. The three runs compare IID
FedAvg, non-IID FedAvg with heterogeneous clients,
and the same non-IID setup with hardware-aware selection. See
`results/followup/federated_s42_r30/centralised_comparison.csv` and
`accuracy_by_round.png` for test accuracy and the gap to the reference.

The RAM report is `results/followup/inference_ram.json`. CPU inference uses
batch size one, one PyTorch thread, and 500 forwards on a fixed input of the
appropriate image shape. The report records process resident RAM before
inference and peak observed resident RAM during inference. The sampled
peak can miss brief allocations between samples. To profile the new
checkpoints for a particular seed, use:

```powershell
.\venv\Scripts\python.exe measure_inference_ram.py --dataset cifar10 --models-dir results/followup/seeds/cifar10/seed_43/models --output results/followup/ram_cifar10_seed43.json
```

After the three runs finish, regenerate the seed accuracy, inference RAM,
and federated client outcome figures from the saved reports:

```powershell
.\venv\Scripts\python.exe report_results.py benchmarks
```

The figures are saved alongside the reports in `results/followup/` by default.
Use `--output-dir` to save figures elsewhere or `--federated-dir` to plot a
different pilot. The pilot's accuracy-by-round figure is generated by
`followup_experiments.py federated` in that run's output directory.

## Original CIFAR-10 Baseline

The CIFAR-10 experiment preserves the MNIST baseline procedure: convolution
layers with 8 and 16 output channels, ReLU, two max pooling layers, a linear
classifier, cross-entropy, Adam at 0.001, batch size 64, and five epochs.
No augmentation, architecture search, or accuracy tuning is applied.

Only input-dependent dimensions change: three RGB channels instead of one,
and `16 * 8 * 8` classifier inputs instead of `16 * 7 * 7` because CIFAR-10
images are 32x32. The original normalization mean 0.1307 and standard deviation
0.3081 are repeated across RGB channels.

Outputs are `cifar10/models/baseline_model.pt` and
`cifar10/results/results_baseline.json`, including epoch losses and training
settings. Training is stochastic, as in the original MNIST code.

## Pruning the Tuned CIFAR-10 CNN

`prune_tuned.py` starts from the 40-epoch CIFAR-10 checkpoint. It compares
filter L1 and BatchNorm scale rankings on the original validation split,
retaining at least 16 channels per layer. The 25% and 50% targets constrain
both parameter count and serialized FP32 checkpoint size. The experiment
also records estimated convolution and linear multiply-accumulates.

The dense continuation, one-shot pruning, and gradual pruning share the
same fine-tuning budget, augmentation, and cosine learning rate schedule.
The default 20-epoch run records validation accuracy at epochs 2, 10,
and 20. Use `--distill` to add a separate student trained against the
frozen dense checkpoint. Validation selects the winner at each target
for test evaluation, warmed-up batch-1 CPU latency, and dynamic INT8
quantization of the classifier.

Reports are written under `cifar10/results/pruning/` and model files under
`cifar10/models/pruning/`. Pruned checkpoints contain channel widths and
a state dict. Restore them with `cifar10.channel_pruning.load_artifact(path)`. The optional
`--unstructured` experiment exports dense and CSR-encoded checkpoints.
CSR in this experiment saves storage and restores dense tensors for inference.
Add `--unstructured-only` to run that comparison with the dense control.
The report also includes classifier INT8 for the source checkpoint and
for every exported unstructured pruning variant.

For repeat runs, use `--seed`, `--selection`, and `--only` to keep the compact
architecture and recovery method fixed. Pass a separately trained tuned
checkpoint with `--checkpoint` for each seed to include baseline-training
variation. `--summarize REPORT REPORT ...` prints means and sample standard
deviations for matching configurations. Use `--run-tag` to distinguish runs
with the same source filename, seed, and epoch count.

In the seed-42, 20-epoch run at the 25% target, the validation-selected
one-shot model kept widths `32, 64, 96, 48`. It reached 87.82% test
accuracy versus 88.34% for the matched dense control and used 507,157 bytes
versus 704,533 bytes (28.0% less). Classifier INT8 kept the same test accuracy
and reduced the file to 484,943 bytes. Median batch-1 CPU latency was
0.508 ms for the compact FP32 model and 0.669 ms for the INT8 variant.

## CIFAR-10 Experiments

The compression and federated programs default to
`cifar10/models/baseline_tuned_model.pt` and use the tuned RGB normalization.
Standalone compression runs classifier INT8, 30% and 60% pruning, and
30% unstructured pruning followed by INT8. Structured pruning removes
channels ranked by BatchNorm scale and keeps at least 16 channels per layer.
Fine-tuning reuses the tuned training split and its crop and flip augmentation.
`prune_tuned.py` also provides matched dense and gradual recovery comparisons.

The CIFAR-10 federated benchmarks start from the tuned checkpoint by default
and report test accuracy before the first round. Use `--checkpoint` and `--output-dir` to run
and save a separate experiment. Communication costs are estimates, and the
combined mode assumes sparse encoding without its storage overhead.

The results notebook compares artifacts with tuned-checkpoint provenance.
The PyTorch edge notebook loads the tuned weights and training history.
The TFLite notebook requires TensorFlow and exports the tuned weights for
FP32 and dynamic-range evaluation.

## CIFAR-10 Non-IID Data and Heterogeneous Clients

The `partitions` suite in `cifar10/run_federated.py` loads the tuned CIFAR-10
checkpoint and uses the data folder and normalization from
`baseline_cifar10.py`. FedAvg uses local SGD with a default learning rate of
0.003, momentum 0.9, one local epoch, and batch size 32.

**Data distribution.** Client data is split either IID (random) or non-IID with
a Dirichlet label split: alpha 0.5 is moderately skewed and alpha 0.1 is highly
skewed, so most clients see only a few classes.

**Heterogeneous clients.** With `--hetero`, each client belongs to one of four
device tiers with an explicit RAM budget, CPU thread limit, speed factor,
network bandwidth, and probability of going offline in a round:

| Tier | RAM budget | CPU threads | Speed factor | Bandwidth | Offline chance |
|---|---|---|---|---|---|
| high | 256 MB | 4 | 1.00 | 100 Mbps | 2% |
| mid | 64 MB | 2 | 0.60 | 50 Mbps | 5% |
| low | 16 MB | 1 | 0.35 | 20 Mbps | 10% |
| tiny | 8 MB | 1 | 0.20 | 5 Mbps | 15% |

A client whose estimated training memory exceeds its budget halves its batch size until it fits
(`--ram-policy adapt`) or is dropped (`--ram-policy drop`). Clients slower than
four times the fastest client in a round (`--deadline-factor`) are dropped as
stragglers. With `--compress int8`, model updates are quantized to INT8 before
upload; downloads stay float32.

**Experiments** (`--preset all`): IID, non-IID alpha 0.5, and non-IID alpha 0.1
with ideal clients; IID and non-IID alpha 0.5 with heterogeneous clients; and
non-IID alpha 0.5 with heterogeneous clients and INT8 updates. The Update 2
results used 10 clients, 10 rounds, and a 5,000-image training subset
(`--data-fraction 0.1`).

**Metrics:** global test accuracy per round, round time, client completion rate,
reason for each dropped client (RAM, offline, deadline), estimated training
memory per client, and upload/download traffic.

**Outputs** in `cifar10/results/`:

- `federated_update2_summary.csv` - one row per experiment
- `federated_update2_settings.json` - settings used
- `federated_<experiment>_rounds.csv` - per-round accuracy, time, and traffic
- `federated_<experiment>_clients.csv` - per-client status, batch size, and memory
- `federated_<experiment>_label_counts.csv` - class distribution per client

These files are ignored by Git. Regenerate them by running the script.
`report_results.py federated` saves accuracy-per-round, summary, and
label-distribution graphs to `cifar10/plots_analysis/`.

**Limitations.** Client compute and network times are simulated: real local
training time on the test machine is divided by the tier's speed factor, and
communication time is computed from update size and bandwidth. Training memory
is an analytical estimate, not a measurement on real devices. Round times
include background load on the test machine. Models were still improving at
round 10, and results are single-run observations, not multi-seed comparisons.
