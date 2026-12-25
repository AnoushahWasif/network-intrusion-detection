# network-intrusion-detection

Detecting and classifying attacks in network flow records (UNSW-NB15), measured the way an analyst queue would feel it: how many attacks are caught when only 1% of normal flows may raise an alert.

The point is to check what most intrusion-detection results skip:
- whether the model leans on testbed artifacts (the TTL features);
- how the rare attack classes do;
- whether a model trained on one network still works on another.

**Status:** done (9 of 9 days). The official test file was scored once, on day 9, with models and thresholds chosen on validation. The cross-dataset test wasn't done (#54).

## Results on the official test file

`make final` scores the test file once and refuses to run again while `reports/test_results.json` exists. Models are fitted on the fitting rows and the threshold is picked at 1% FPR on validation; nothing is chosen on test. The test file has 82,332 flows (45,332 attacks, 37,000 normal); 4,247 of them repeat a training row, and every number barely moves without them.

| Binary LightGBM | Validation recall | Test recall (95% interval) | Test FPR | Test PR-AUC |
|---|---|---|---|---|
| With TTL | 0.893 at 1.0% FPR | 0.919 (0.916-0.921) | **5.3%** | 0.989 |
| Without TTL | 0.888 at 1.0% FPR | 0.911 (0.908-0.914) | **4.7%** | 0.988 |

| Class-weighted LightGBM | Validation macro-F1 | Test macro-F1 | Normal flows given an attack label (test) |
|---|---|---|---|
| With TTL | 0.630 | 0.523 | 33% |
| Without TTL | 0.607 | 0.514 | 33% |

![dload on normal training flows, normal test flows and test false alarms](reports/figures/09_test_dload.png)

What I take from it:

- **The false-alarm budget didn't hold.** The threshold that gave 1% FPR on validation gives 4.7% on test without TTL: 1,726 alerts on 37,000 normal flows, 466 per 10,000 instead of 100. Recall went up (0.911) only because the threshold is effectively looser on this traffic. In an analyst queue, that's five times the expected noise.
- **Normal test traffic is slower than normal training traffic.** The median `dload` (bytes per second coming back) is 7,679 on test against 336,121 in train, and the median duration 0.22 s against 0.04 s (`make test-false-alarms`). The no-TTL model learned "little comes back = attack" (day 7), and `dload` is the top reason for 86% of the test false alarms.
- **The multi-class model calls 28% of normal test flows Fuzzers** (10,409 of 37,000), so a third of normal traffic gets some attack label. That's the same weak spot as validation (12%), and it's much worse here.
- **Per attack category, test recall matches validation** (without TTL: Generic 0.997, DoS 0.978, Exploits 0.959, Analysis 0.919, Fuzzers 0.458). The model recognises the attacks fine. What changed is normal traffic.
- **Recalibrating would cost recall.** For diagnosis only (it's tuned on test, so it isn't a result): the threshold that gives 1% FPR on test catches 0.860 of attacks, against 0.888 on validation.

This is the official split of one dataset from one testbed. A different network would most likely move normal traffic further, which is what the cross-dataset test (#54) was meant to measure.

### Follow-up: setting the threshold again on the new traffic

`make recalibrate` tries what someone deploying this could do: keep the model, collect some flows believed to be normal on the new network, and set the 1% threshold on those. The test file is halved with copies of a flow on one side; samples come from one half and the rates are measured on the other. No-TTL LightGBM, median and 5-95% range over 200 draws (10 splits for the first row):

| Normal flows collected | False-alarm rate | Recall |
|---|---|---|
| None (validation threshold) | 4.7% (4.6-4.9) | 0.911 (0.908-0.915) |
| 100 | 1.6% (0.3-4.7) | 0.875 (0.833-0.910) |
| 300 | 1.3% (0.5-2.3) | 0.868 (0.847-0.888) |
| 1,000 | 1.0% (0.6-1.6) | 0.860 (0.848-0.875) |
| 3,000 | 1.0% (0.8-1.4) | 0.860 (0.853-0.870) |
| 10,000 | 1.0% (0.8-1.2) | 0.860 (0.855-0.866) |

The same with 3,000 flows, when some of them are attacks nobody noticed:

| Attacks in the sample | False-alarm rate | Recall |
|---|---|---|
| 0.5% (15 flows) | 0.6% | 0.847 (0.837-0.857) |
| 1% (30 flows) | 0.2% | 0.819 (0.776-0.837) |
| 5% (150 flows) | 0.0% | 0.197 (0.148-0.247) |

- **About 1,000 normal flows bring the budget back**, at the cost of 5 points of recall. With 100, one draw in three still gives over 2% false alarms.
- **A dirty sample fails quietly.** With 5% attacks in it the false alarms disappear, which looks like success, while four in five attacks are missed. Someone already inside the network while the sample is collected would cause exactly that.
- **This is the best case.** Samples are drawn at random from the same traffic they're measured on. A real one comes from one stretch of time, and traffic keeps changing.

This came after the one scoring of the test file, so it's a follow-up, not a replacement for the table at the top.

## Validation results (days 4 to 8)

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
| Logistic regression (class-weighted) | 0.426 | 0.421 | 0.680 |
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

Caveats: models aren't tuned and use the day 4 settings; the run takes about 12 minutes on my laptop. It took 113 until logistic regression was limited to one BLAS thread (#27).

**Anomaly detection vs supervised** (`make anomaly`, `make unseen`). An isolation forest and an autoencoder (scikit-learn MLP, reconstruction error as the score) are fitted on normal fitting flows only, never seeing an attack, and scored like day 4: recall at 1% FPR on validation.

| Model | Recall with TTL | Without TTL | PR-AUC (with / without) |
|---|---|---|---|
| LightGBM, supervised (day 4) | 0.893 (0.889-0.897) | 0.888 (0.884-0.892) | 0.997 / 0.997 |
| Autoencoder, normal flows only | 0.424 (0.418-0.430) | 0.058 (0.055-0.061) | 0.954 / 0.921 |
| Isolation forest, normal flows only | 0.199 (0.194-0.204) | 0.251 (0.245-0.256) | 0.917 / 0.906 |

The usual argument for anomaly detection is attacks nobody has labelled yet. To test it, LightGBM was refitted 9 times, each time without one attack category, and scored on that category's validation flows. Recall at 1% FPR, with TTL:

| Category | Supervised, seen | Supervised, never seen | Autoencoder | Isolation forest |
|---|---|---|---|---|
| Worms (26 flows) | 1.000 | 1.000 | 0.115 | 0.038 |
| Backdoor | 0.994 | 0.986 | 0.223 | 0.011 |
| Generic | 0.999 | 0.984 | 0.933 | 0.573 |
| DoS | 0.990 | 0.978 | 0.188 | 0.011 |
| Exploits | 0.970 | 0.906 | 0.243 | 0.009 |
| Shellcode | 0.877 | 0.802 | 0.035 | 0.000 |
| Reconnaissance | 0.993 | 0.762 | 0.069 | 0.002 |
| Analysis | 0.775 | 0.715 | 0.168 | 0.007 |
| Fuzzers | 0.400 | 0.161 | 0.077 | 0.020 |

What I take from it:

- **On this dataset, a supervised model that never saw an attack category still beats both anomaly detectors on it**, in every category with TTL. UNSW-NB15's attacks come from one tool in one testbed and share a lot (day 5 showed Exploits, DoS, Backdoor and Analysis blurring together), so learning any of them teaches most of the others.
- **The one exception is Generic without TTL.** The unseen supervised model drops to 0.314 there, while the isolation forest catches 0.737. With TTL the unseen model gets 0.984: its reach to new categories leans on the testbed's TTL values.
- **The autoencoder mostly finds TTL.** Its recall falls from 0.424 to 0.058 without the TTL columns, and with them most of what it catches is Generic.
- **The isolation forest can't rank values beyond anything normal.** Its splits are drawn inside the normal flows' range, so a flow far outside it is isolated no faster than the most extreme normal flow. It catches little except Generic.
- **Fuzzers is the hard case for everything:** 0.400 even when seen, because Fuzzers flows look like normal traffic (day 5: 11% of normal flows are labelled Fuzzers).

Caveats: "never seen" here still means the same testbed, the same attack tool and the same TTL values, which is much easier than a new attack on a new network; a cross-dataset test (#54) would be the real version. Both detectors use default settings, untuned. PR-AUC flatters them: the autoencoder's 0.954 sits next to 0.424 recall at 1% FPR.

**Why a flow was flagged** (`make explain`). SHAP values from LightGBM's built-in TreeSHAP, one-hot columns summed back to their field, for the day 4 LightGBM at the 1% FPR threshold (21,427 alerts with TTL, 112 of them false).

![Mean SHAP with and without TTL](reports/figures/07_importance.png)

The strongest reason behind each alert:

| Alerts | With TTL | Without TTL |
|---|---|---|
| Every attack category | `sttl`, 98-100% of alerts | `dload` in 8 of 9 (65-97%) |
| Generic | `sttl` 100% | `ct_dst_sport_ltm` 93% |
| False alarms (normal flows flagged) | `sttl` 100% | `dload` 76%, `ackdat` 19% |

The first DoS alert in validation, explained by each model:

- with TTL: `sttl = 254 (+4.08)`, `sbytes = 200 (+0.78)`, `ct_srv_dst = 1 (+0.42)`
- without TTL: `dload = 0 (+2.84)`, `sbytes = 200 (+0.56)`, `ct_dst_src_ltm = 1 (+0.50)`

What I take from it:

- **With TTL, every explanation says the same thing.** `sttl` has a mean |SHAP| of 5.7, almost six times the next column, and it's the top reason for nearly every alert and every false alarm. "sttl = 254" isn't a reason an analyst can act on; it's the testbed. Recall barely moves without it (0.893 vs 0.888, day 4), so the no-TTL model is the one worth explaining.
- **Without TTL, the main reason is "nothing came back".** `dload = 0` (no data from the destination) is true for 65% of attack flows in train and 12% of normal ones. That's at least behaviour: scans, floods and failed exploits often get no answer. It's also why 76% of the false alarms are flagged for the same reason.
- **Generic is recognised by `ct_dst_sport_ltm`**: many recent connections to the same destination and source port.

Reason text is built from known column names and a capped copy of the flow value with control and bidi characters removed, because the values come from whoever sent the traffic and end up on the day 8 dashboard.

Caveats: SHAP says what the model used, not what caused the attack; the top-reason shares are over alerts only, so missed attacks aren't explained here.

### Day 8: replay dashboard

![Replay dashboard: tiles for flows replayed, alerts, false alarms and missed attacks, an alert feed with SHAP reasons, and recall per category](reports/figures/08_dashboard.png)

`make dashboard` opens a local Streamlit page that replays the validation flows (or, since day 9, the official test file) through the no-TTL LightGBM, a batch per tick, at the same 1%-FPR threshold as day 4. Each alert shows its score, the true category, whether it was right, and its top three SHAP reasons. The tiles count alerts, false alarms and missed attacks as the replay goes.

- It started on **validation** flows only, because showing the test file with labels before day 9 would have been scoring it early. After the one scoring, the test file is a second choice with the same model and threshold. Expect about five times the false alarms there (see above).
- Nothing is saved or loaded: the model is fitted when the page starts (about 45 seconds on this laptop), so there's no model file to swap.
- The flows are shuffled once with a fixed seed. The training file opens with 47,911 normal flows in a row, so file order would show nothing for minutes.
- The server binds to 127.0.0.1 with Streamlit's usage stats off. Flow text (proto, service, state, reason values) is cleaned the same way as day 7, and the page never renders raw HTML.

After the first 1,200 flows in the screenshot: 733 alerts, 6 false alarms, 102 missed attacks, most of them Fuzzers (44 of 132 caught), as on day 4.

Limits: a 500-flow step takes about 1.3 s on the real data, mostly SHAP for the alerts, so at the fastest speed ticks run back to back rather than every 0.25 s. The third reason is often cut off in the feed (hover to read it). It's a replay of recorded flows, not live capture.

## What was built

1. Load the official UNSW-NB15 train and test files, checked by hash; EDA of attack categories and imbalance
2. One preprocessing pipeline fitted on train only, with leakage checks
3. Binary detection at a fixed false-alarm rate: baselines, random forest, LightGBM, with and without the TTL features
4. Multi-class attack classification with recall per class
5. Anomaly detection trained on normal traffic only vs supervised models, including on attack categories the supervised model never saw
6. SHAP reasons for each alert (LightGBM's built-in TreeSHAP)
7. A Streamlit dashboard that replays held-out flows as live alerts
8. One scoring of the official test file, with the false alarms explained
9. Not done: a cross-dataset test on the NetFlow versions of UNSW-NB15 and CSE-CIC-IDS2018 (#54). The files sit behind a browser-only download of several GB

## Limitations

- **One lab dataset.** UNSW-NB15 was generated in one testbed, with attacks from one tool. Even its own official test file moved the false-alarm rate from 1% to about 5%, until the threshold was set again on that traffic. Don't expect these numbers on a real network, and don't use this as a production NIDS.
- **No cross-dataset result** (#54), so how far the model travels is untested beyond the drift above.
- **The TTL columns are testbed artifacts.** With them, nearly every explanation is "sttl = 254". The no-TTL model loses little recall and is the one to use.
- **Easy-to-shape features.** The no-TTL model leans on `dload` (how much comes back). An attacker who makes the target answer, or normal traffic that gets little back, moves it. That's exactly the test-set false alarms.
- **Fuzzers stay hard:** under half are caught at the budget, and the multi-class model confuses them with normal traffic in both directions.
- **Untuned models**, default settings from day 4.
- **Flow features only**, no payloads. The dashboard replays recorded flows; it doesn't capture traffic.

## Stack

Python 3.12, uv, pandas, scikit-learn, LightGBM, matplotlib, Streamlit, pytest, ruff. CI: GitHub Actions with ruff, pytest, pip-audit, Semgrep and Gitleaks, actions pinned to commit SHAs.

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
make multiclass   # day 5 comparison, about 12 minutes; writes reports/multiclass_validation.json
make anomaly      # day 6 detectors vs supervised, about 5 minutes
make unseen       # day 6 supervised refitted without each attack category, about 6 minutes
make explain      # day 7 SHAP importance and top reasons, about 6 minutes
make final        # day 9 one scoring of the test file, about 7 minutes; refuses a second run
make test-false-alarms  # day 9 where the test false alarms come from
make recalibrate  # follow-up: threshold set again on n normal test flows, about 11 minutes on a busy laptop
make dashboard    # day 8 replay page on http://127.0.0.1:8501
```

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

MIT
