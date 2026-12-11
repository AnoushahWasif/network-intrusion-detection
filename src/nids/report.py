"""Reports are strict JSON: NaN and infinity (a precision with no alerts, a category with no
rows) are written as null, so any JSON parser can read them."""

import json
import math
from pathlib import Path


def finite(value):
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [finite(v) for v in value]
    return value if not isinstance(value, float) or math.isfinite(value) else None


def write(rows, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(finite(rows), indent=2, allow_nan=False) + "\n")
