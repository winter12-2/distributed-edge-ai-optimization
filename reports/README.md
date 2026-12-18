# Edge AI results across MNIST, CIFAR-10 and UCI HAR

The largest storage gains did not translate into comparable reductions in host memory. For example, the HAR compact network used **51.55% fewer bytes** than its matched dense control, while peak process memory fell by **0.23 MiB**. In a separate training experiment, quantizing HAR uploads reduced total simulated payload by **37.48%**.

| Evidence | Contents |
|---|---|
| [All measurements](tables/runs.csv) | 82 records with dataset, experiment protocol, seed where known, method, metrics and source path |
| [Method summaries](tables/summary.csv) | 44 groups with means and sample standard deviations of the primary score |
| [Within-study comparisons](tables/comparisons.csv) | 22 comparisons with explicit controls, score differences and resource changes |
| [HAR participant results](tables/har_participants.csv) | 9 held-out participants × 3 methods × 3 seeds |

A record can describe a separate measurement of the same model. For example, HAR C appears in the training ladder and as the compression reference. Do not count these as independent training runs. Blank cells mean unavailable or inapplicable. Image studies use test accuracy and HAR uses test macro-F1. Compare changes within each study. A positive score difference favors the candidate.

## 1. What does compression change?

| Comparison | Control score (%) | Candidate score (%) | Change (pp) | File reduction |
|---|---:|---:|---:|---:|
| MNIST classifier INT8 | 98.64 | 98.61 | −0.03 | 57.78% |
| CIFAR-10 classifier INT8 | 88.67 | 88.63 | −0.03 | 6.44% |
| HAR A classifier INT8 | 89.17 | 89.17 | +0.002 | 43.78% |
| HAR C classifier INT8 | 92.75 | 92.79 | +0.035 | 21.37% |
| MNIST 30% channel masking | 98.64 | 98.54 | −0.10 | −0.21% |
| CIFAR-10 30% physical pruning | 88.67 | 84.15 | −4.52 | 48.48% |
| CIFAR-10 one-shot recovery | 88.34 | 87.82 | −0.52 | 28.02% |
| HAR C one-shot recovery | 92.33 | 92.57 | +0.24 | 51.55% |

The two 30% image runs use two recovery epochs and compare against the original baseline. Only CIFAR physically removes channels in that sweep. A negative file reduction means the file grew. The 20-epoch comparisons use a dense continuation control and separate pruning targets. The CIFAR recovery comparison has one seed. The other rows average seeds 42, 43 and 44. No Rung B INT8 measurement exists.

![File reduction and score change within each matched compression comparison](figures/compression.png)

### File size and memory

![Classifier-only quantization reduces file size while peak host RSS increases across all four model families](figures/memory.png)

Image RAM profiles are independent checkpoint measurements with unrecorded seeds. They have separate rows so a single measurement is never silently copied into three seed trials. HAR memory values come from fresh CPU workers. RSS includes the runtime and allocator. These measurements do not establish physical device fit or battery savings.

The HAR compression rows retain both the original batch-one timing and the rotating-order check. The original base run had a 27.19 ms seed-42 p95 spike. Interleaved mean medians were 0.354 ms for C, 0.464 for classifier INT8, 0.360 for dense continuation and 0.306 for one-shot recovery. Avoid ranking these against the six-thread CIFAR measurements.

## 2. How much communication does INT8 save?

| Protocol | FP32 total (MiB) | INT8 total (MiB) | Total reduction | Score change (pp) |
|---|---:|---:|---:|---:|
| MNIST · 5 clients, 10 rounds, symmetric estimate | 3.471 | 0.868 | 75.00% | +0.07 |
| CIFAR-10 · 10 clients, 10 rounds, warm start | 128.15 | 81.85 | 36.13% | −0.15 |
| HAR · 17 clients, 30 rounds, from scratch | 240.479 | 150.347 | 37.48% | −0.012 |

![Modeled communication reductions and score differences by protocol](figures/communication.png)

The MNIST cost formula applies the compressed rate in both directions. CIFAR and HAR use FP32 downloads. CIFAR compares heterogeneous clients at Dirichlet α = 0.5 with 62% versus 58% average completion. The full-data CIFAR selection pilot is a separate experiment. Image communication results are single-run observations. All traffic here is simulated payload accounting and excludes wire overhead.

## 3. What happens with one client per participant?

The HAR study selects 0.01 by last-round validation performance. Natural FP32 reached 89.42% mean test macro-F1, IID FP32 90.46%, and natural INT8 89.41%. IID minus natural was +1.05 ± 0.56 pp across matched seeds. INT8 minus natural was −0.012 ± 0.020 pp. These descriptive results do not establish statistical equivalence.

![Validation macro-F1 during 30 rounds, with shaded seed ranges](figures/11_har_federated_curves.png)

![Stacked modeled upload and download traffic for each HAR arm](figures/12_har_traffic.png)

Natural FP32 was 3.34 pp below centralized C using unrounded scores. The older HAR master table shows 3.33 pp because it subtracts rounded percentages. The central and federated budgets and optimizers differ. This gap cannot be attributed to one mechanism.

![Per-participant macro-F1 for the three federated methods](figures/13_har_participants.png)

The natural FP32 mean for participant 10 was 59.84%. The aggregate score conceals this much lower performance. Both natural arms use the same training participants. The IID control redistributes their windows while preserving the held-out people.

![Window counts per activity in natural and IID training partitions for seed 42](figures/A12_har_client_counts.png)

## Rebuild and interpretation

Run from the repository root in the project environment.

```powershell
.\venv\Scripts\python.exe report_results.py cross-dataset
.\venv\Scripts\python.exe -m unittest discover -s reporting/tests -v
```

The command rebuilds four CSVs in `reports/tables/` and seven figures in `reports/figures/`. This Markdown commentary describes the published snapshot. Review it manually if inputs change. Use `--output-dir` for another destination. The default reads the tracked HAR logs, CIFAR historical snapshots and [portable image measurements](../reporting/image_runs.csv). No training, checkpoint loading or test inference is required.

Use `--refresh-images` only when the complete local image experiment logs and checkpoint files are available. This replaces the portable image snapshot using the original source paths, including file sizes from each seed directory. Some referenced files are excluded from Git. The image sweep uses the actual saved checkpoint sizes. The separate image RAM rows use the sizes recorded by the profiler.

- `_pct` fields use percentages, `_pp` fields use percentage points and `_mib` fields use 1,048,576 bytes per MiB. Negative RSS changes mean lower memory use.
- Score differences use candidate minus reference on matching seeds before averaging. Savings use 100 × (1 − candidate / reference) within each pair. A blank SD means only one observation.
- HAR participant statistics summarize each seed separately before averaging. The same nine people appear across seeds. They do not represent 27 independent participants.
- Earlier MNIST baseline numbers, separate CIFAR snapshots, the short pruning sweep and the longer recovery experiment have distinct protocols. The tables keep these experiment families separate.
