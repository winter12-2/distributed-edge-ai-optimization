# Distributed Edge AI Optimization

Compare CNN compression, federated communication, and inference RAM on MNIST,
CIFAR-10 and UCI HAR.

## Quickstart

From the repository root in PowerShell, install the dependencies in your
`venv` and run either dataset pipeline.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe mnist\run_pipeline.py
.\venv\Scripts\python.exe cifar10\run_pipeline.py --train-baseline
```

MNIST trains its baseline on each pipeline run. Once the tuned CIFAR-10
checkpoint exists, omit `--train-baseline` to reuse it.

UCI HAR has its own pipeline (participant splits, centralized ladder, matched
compression and federated learning). See the [UCI HAR README](uci_har/README.md)
and run its commands from inside `uci_har/`.

## Reports

```powershell
.\venv\Scripts\python.exe report_results.py dataset mnist
.\venv\Scripts\python.exe report_results.py dataset cifar10 --federated
.\venv\Scripts\python.exe report_results.py benchmarks
```

Dataset metrics live in `mnist/results/` and `cifar10/results/`, with
federated runs in each dataset's `results/federated/` folder. UCI HAR results
live in `uci_har/results/`, with combined tables in `uci_har/results/final/`.
Cross-dataset run data lives in `results/followup/`. Figures live under each
dataset's `figures/` and under `figures/followup/` for cross-dataset benchmarks.

Git tracks published dataset figures, selected MNIST metrics, and CIFAR-10
experiment snapshots. Generated reports and checkpoints stay local.

See the [experiment notes](docs/experiments.md) for individual recipes,
federated settings, historical outcomes, and the follow-up workflow.

## Citation

If you use this software in your research, please cite it using
[CITATION.cff](CITATION.cff) and include the commit you used so others can
reproduce your experiments. Please also cite the datasets you used.

## Dataset attribution

- **[MNIST](http://yann.lecun.com/exdb/mnist/)** — Yann LeCun, Corinna Cortes,
  and Christopher J. C. Burges. *The MNIST Database of Handwritten Digits*.
- **[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)** — Alex Krizhevsky,
  Vinod Nair, and Geoffrey Hinton. The dataset creators recommend citing
  Alex Krizhevsky's [*Learning Multiple Layers of Features from Tiny Images*](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf) (2009).
- **[UCI HAR](https://doi.org/10.24432/C54S4K)** — Jorge Reyes-Ortiz, Davide
  Anguita, Alessandro Ghio, Luca Oneto, and Xavier Parra (2013).
  *Human Activity Recognition Using Smartphones*. UCI Machine Learning
  Repository. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## License

The project's original code is available under the [MIT License](LICENSE).
The datasets remain subject to their respective terms.
