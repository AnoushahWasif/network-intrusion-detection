"""Mean |SHAP| per column, LightGBM with and without TTL, from reports/shap_validation.json.

usage: python scripts/importance_figure.py REPORT OUT.png [N]
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

report, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
rows = {r["with_ttl"]: r["importance"] for r in json.loads(Path(report).read_text())}
with_ttl, without = rows[True], rows[False]
top = list(with_ttl)[:n]
for col in without:  # keep what the no-TTL model leans on, even if it isn't in the top n above
    if len(top) >= n + 3:
        break
    if col not in top and list(without).index(col) < n:
        top.append(col)
top = top[::-1]

fig, ax = plt.subplots(figsize=(7, 0.32 * len(top) + 1.2))
y = range(len(top))
ax.barh(
    [i + 0.2 for i in y], [with_ttl[c] for c in top], height=0.38, color="#257de0", label="with TTL"
)
ax.barh(
    [i - 0.2 for i in y],
    [without.get(c, 0) for c in top],
    height=0.38,
    color="#f47230",
    label="without TTL",
)
ax.set_yticks(list(y), top)
ax.set_xlabel("mean |SHAP| on validation flows (log-odds)")
ax.set_title("What LightGBM leans on")
ax.legend(frameon=False, loc="lower right")
ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(out, dpi=150)
