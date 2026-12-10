# network-intrusion-detection

Detecting and classifying attacks in network flow records (UNSW-NB15), measured the way an analyst queue would feel it: how many attacks are caught when only 1% of normal flows may raise an alert.

The point is to check what most intrusion-detection results skip:
- whether the model leans on testbed artifacts (the TTL features);
- how the rare attack classes do;
- whether a model trained on one network still works on another.

**Status:** in progress (day 4 of 9: binary detection). The official test file hasn't been scored yet; every number below is on validation.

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
```

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

MIT
