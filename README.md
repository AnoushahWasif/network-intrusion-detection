# network-intrusion-detection

Detecting and classifying attacks in network flow records (UNSW-NB15), measured the way an analyst queue would feel it: how many attacks are caught when only 1% of normal flows may raise an alert.

The point is to check what most intrusion-detection results skip:
- whether the model leans on testbed artifacts (the TTL features);
- how the rare attack classes do;
- whether a model trained on one network still works on another.

**Status:** in progress (day 5 of 9: attack categories). The official test file hasn't been scored yet; every number below is on validation.

## Results so far

**The data** (`make data-check`): 175,341 training and 82,332 test flows, 9 attack categories from Generic (40,000 in train) down to Worms (130). 38.6% of training rows repeat another row, and 8,472 share their features with a row of a different category. 4,247 test rows also appear in train.

**Binary detection** (attack vs normal), recall when at most 1% of normal flows raise an alert. The threshold is picked on validation (11,200 normal, 23,868 attack flows); 95% bootstrap interval in brackets.

| Model | With TTL | Without TTL | PR-AUC (with / without) |
|---|---|---|---|
| LightGBM | 0.893 (0.889-0.897) | 0.888 (0.884-0.892) | 0.997 / 0.997 |
| Random forest | 0.884 (0.880-0.888) | 0.883 (0.878-0.887) | 0.996 / 0.996 |
| Logistic regression | 0.800 (0.795-0.805) | 0.701 (0.694-0.706) | 0.993 / 0.988 |
| TTL alone (`sttl`, no learning) | 0.000 | n/a | 0.900 |
| Majority class | 0.000 | 0.000 | 0.681 |

What I take from it:
![Source TTL values by class](reports/figures/01_sttl.png)

- **TTL alone ranks well but can't be used as a rule.** It has few distinct values, and so many normal flows share the top one that flagging it would break the 1% budget, so it catches nothing: `sttl = 254` holds 103,513 attacks but also 20% of normal flows. PR-AUC hides that. More in [the EDA notebook](notebooks/01_eda.ipynb).
- **The tree models barely need TTL** (0.893 vs 0.888). The worry that TTL gives the label away holds for logistic regression (0.800 vs 0.701), not for the trees.
- **Copies of a flow across fitting and validation rows** (64% of validation attacks had one with a plain random split) inflated tree recall by about 1 point. The split now keeps copies together and the leakage check refuses them.

Caveats: the threshold is chosen on the same validation rows it's reported on, so these are slightly optimistic; models aren't tuned yet; the test file is scored once, at the end.

**Attack category** (Normal + 9 attacks, `make multiclass`), same validation rows. Each flow gets its most likely category; there's no alert budget here.

| Model | Macro-F1 with TTL | Without TTL | Accuracy (with TTL) |
|---|---|---|---|
| LightGBM, class-weighted | 0.630 | 0.607 | 0.789 |
| Random forest (class-weighted) | 0.612 | 0.586 | 0.793 |
| LightGBM, unweighted | 0.472 | 0.472 | 0.773 |
| Logistic regression (class-weighted) | 0.425 | 0.421 | 0.679 |
| Majority class (Normal) | 0.048 | 0.048 | 0.319 |

Recall per category for the weighted LightGBM, with TTL (95% bootstrap interval), and the share of each attack predicted Normal, which raises no alert at all:

| Category | Validation flows | Recall | Predicted Normal |
|---|---|---|---|
| Generic | 8,000 | 0.983 (0.980-0.986) | 0.000 |
| Shellcode | 227 | 0.872 (0.828-0.912) | 0.000 |
| Fuzzers | 3,637 | 0.842 (0.831-0.854) | 0.056 |
| Reconnaissance | 2,098 | 0.780 (0.763-0.798) | 0.001 |
| Worms | 26 | 0.731 (0.538-0.885) | 0.000 |
| Exploits | 6,679 | 0.545 (0.533-0.557) | 0.006 |
| Backdoor | 349 | 0.539 (0.487-0.590) | 0.006 |
| DoS | 2,452 | 0.460 (0.440-0.480) | 0.002 |
| Analysis | 400 | 0.273 (0.230-0.320) | 0.083 |
| Normal | 11,200 | 0.877 (0.871-0.883) | n/a |

![Confusion matrix, weighted LightGBM with TTL](reports/figures/05_confusion.png)

What I take from it:

- **Exploits, DoS, Backdoor and Analysis blur into each other.** 32% of DoS flows are called Backdoor, and 18% of Exploits are called DoS. They still raise an alert: only 1.2% of all attacks (283 of 23,868) are predicted Normal. So the model is better at "this is an attack" than at "this is which attack".
- **Class weights matter more than the model.** Unweighted LightGBM calls 79% of DoS flows Exploits (DoS recall 0.06) and scores 0.472 macro-F1; with balanced weights it's 0.630, ahead of the random forest.
- **Without a budget, 12% of normal flows land in an attack category**, mostly Fuzzers (1,217 of 11,200). Day 4's 1% budget is the setting for raising alerts; this model is for labelling them.
- **TTL helps a little** (0.630 vs 0.607 for the weighted LightGBM), about as much as in day 4.
- **Worms has 26 validation flows**, so its recall could be anywhere from about 0.54 to 0.89.

Caveats: models aren't tuned and use the day 4 settings; the run takes about 2 hours on my laptop, not yet profiled (#27).

## Planned approach

1. Load the official UNSW-NB15 train and test files, checked by hash; EDA of attack categories and imbalance
2. One preprocessing pipeline fitted on train only, with leakage checks
3. Binary detection at a fixed false-alarm rate: baselines, random forest, LightGBM, with and without the TTL features
4. Multi-class attack classification with recall per class
5. Anomaly detection trained on normal traffic only vs supervised models
6. SHAP reasons for each alert
7. A Streamlit dashboard that replays test flows as live alerts
8. A cross-dataset test on the NetFlow versions of UNSW-NB15 and CSE-CIC-IDS2018

## Stack

Python 3.12, uv, pandas, scikit-learn, LightGBM, matplotlib, pytest, ruff. CI: GitHub Actions with ruff, pytest, pip-audit and Gitleaks.

## Data

[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (Moustafa and Slay, 2015 and 2016), free for academic research. Data and trained models are never committed or re-hosted.

Getting the files (once, by hand: the official link is a SharePoint folder share with no stable direct link to each file, so a download script would break whenever the share changes):

1. From the dataset page, open the download link and go to the "Training and Testing Sets" folder.
2. Save `UNSW_NB15_training-set.csv` (175,341 rows) and `UNSW_NB15_testing-set.csv` (82,332 rows) into `data/raw/`.
3. `make data-check`. It refuses any file whose SHA-256 doesn't match `config/data.sha256`. That file is written once by `make data-pin`, after the files pass every check, and is committed.

The loader also refuses wrong columns, non-numeric or negative values, unknown attack categories, a label that disagrees with its category, and the two files swapped.

## Quick start

```bash
uv sync
make lint test
make data-check   # after putting the two CSVs in data/raw/
make binary       # day 4 comparison, about 3 minutes; writes reports/binary_validation.json
make multiclass   # day 5 comparison, about 2 hours (#27); writes reports/multiclass_validation.json
```

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

MIT
