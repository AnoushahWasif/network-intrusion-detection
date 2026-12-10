"""Row-normalised confusion matrix for one model in reports/multiclass_validation.json.

usage: python scripts/confusion_figure.py REPORT MODEL ttl|nottl OUT.png
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

report, model, with_ttl, out = sys.argv[1], sys.argv[2], sys.argv[3] == "ttl", sys.argv[4]
row = next(
    r
    for r in json.loads(Path(report).read_text())
    if r["model"] == model and r["with_ttl"] == with_ttl
)
classes = row["classes"]
counts = np.array(row["confusion"])
shares = counts / counts.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(7.2, 6))
ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
for i in range(len(classes)):
    for j in range(len(classes)):
        if counts[i, j]:
            v = shares[i, j]
            label = f"{v:.2f}" if v >= 0.005 else "<.01"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if v > 0.55 else "#333333",
            )
names = [f"{c} ({counts[i].sum():,})" for i, c in enumerate(classes)]
ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
ax.set_yticks(range(len(classes)), names)
ax.set_xlabel("predicted")
ax.set_ylabel("true category (validation flows)")
ttl = "with" if with_ttl else "without"
ax.set_title(f"{model}, {ttl} TTL: share of each true category", fontsize=11)
for side in ax.spines.values():
    side.set_visible(False)
fig.tight_layout()
fig.savefig(out, dpi=150)
