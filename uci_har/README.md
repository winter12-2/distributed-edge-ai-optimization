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

The test set isn't used yet. We only evaluate on it once at the end, after everything is locked.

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