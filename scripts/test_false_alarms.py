"""Where the test file's false alarms come from (day 9). Analysis only: same model and validation
threshold as nids.final, nothing chosen here feeds back into a model or threshold.

The "test-picked threshold" line is the threshold that would give 1% FPR on test itself. It's a
diagnostic of how far validation is from test, not a result: it's tuned on test.

usage: python scripts/test_false_alarms.py REPORT.json FIGURE.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nids.data import CATEGORICAL, LABEL, load
from nids.evaluate import threshold_at_fpr
from nids.explain import contributions, top_reason_shares
from nids.features import columns, split_validation
from nids.models import attack_scores, lightgbm
from nids.report import write

if len(sys.argv) != 3:
    sys.exit(__doc__.strip().splitlines()[-1])
report, figure = Path(sys.argv[1]), Path(sys.argv[2])

train, test = load("train"), load("test")
splits = split_validation(train)
cols = columns(with_ttl=False)
model = lightgbm(with_ttl=False).fit(splits.fit[cols], splits.fit[LABEL])
threshold = threshold_at_fpr(splits.valid[LABEL], attack_scores(model, splits.valid[cols]))
scores = attack_scores(model, test[cols])

normal_train = train[train[LABEL] == 0]
is_normal = (test[LABEL] == 0).to_numpy()
normal_test = test[is_normal]
false_alarms = normal_test[scores[is_normal] >= threshold]
contrib, _ = contributions(model, false_alarms[cols])
test_threshold = threshold_at_fpr(test[LABEL], scores)


def profile(df):
    return {
        "rows": len(df),
        "dload_median": float(df["dload"].median()),
        "dload_zero_share": float((df["dload"] == 0).mean()),
        "dur_median": float(df["dur"].median()),
        "sbytes_median": float(df["sbytes"].median()),
        **{f"{c}_top": df[c].value_counts(normalize=True).head(3).to_dict() for c in CATEGORICAL},
    }


result = {
    "model": "lightgbm without TTL",
    "validation_threshold": threshold,
    "test_fpr_at_validation_threshold": len(false_alarms) / len(normal_test),
    "normal_share": {"train": float((train[LABEL] == 0).mean()), "test": float(is_normal.mean())},
    "train_normal": profile(normal_train),
    "test_normal": profile(normal_test),
    "test_false_alarms": profile(false_alarms),
    "false_alarm_top_reasons": top_reason_shares(contrib, 5),
    "diagnostic_test_picked_threshold": test_threshold,
    "diagnostic_recall_at_test_picked_threshold": float(
        (scores[~is_normal] >= test_threshold).mean()
    ),
}
write(result, report)
print(f"test FPR at the validation threshold: {result['test_fpr_at_validation_threshold']:.4f}")
for name in ("train_normal", "test_normal", "test_false_alarms"):
    p = result[name]
    print(
        f"{name:<18} rows {p['rows']:>6,}  dload median {p['dload_median']:>11,.0f}  "
        f"dload=0 {p['dload_zero_share']:.3f}  dur median {p['dur_median']:.3f}"
    )
print(
    "false-alarm top reasons:",
    {k: round(v, 3) for k, v in result["false_alarm_top_reasons"].items()},
)
diagnostic = result["diagnostic_recall_at_test_picked_threshold"]
print(f"diagnostic only (tuned on test): recall {diagnostic:.3f} at 1% test FPR")

fig, ax = plt.subplots(figsize=(7, 3.6))
groups = [
    (normal_train, "normal flows, train", "#8c8c8c"),
    (normal_test, "normal flows, test", "#257de0"),
    (false_alarms, "test false alarms", "#f47230"),
]
for df, label, color in groups:
    x = np.sort(np.log10(df["dload"].to_numpy() + 1))
    ax.step(
        x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, linewidth=2, label=label
    )
ax.set_xlabel("dload, bytes/s coming back (log10 of 1 + value)")
ax.set_ylabel("share of flows at or below")
ax.set_title("Normal test traffic gets less back than normal training traffic")
ax.legend(frameon=False, loc="lower right")
ax.grid(color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
figure.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(figure, dpi=150)
