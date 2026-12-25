.PHONY: install lint format test data-pin data-check binary multiclass confusion-figure anomaly unseen explain importance-figure dashboard final test-false-alarms recalibrate

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

# Once, after downloading the two CSVs by hand: record their SHA-256 in config/data.sha256
data-pin:
	uv run python -m nids.data pin

data-check:
	uv run python -m nids.data check

# Day 4: binary detection at 1% FPR on validation, with and without TTL
binary:
	uv run python -m nids.models

# Day 5: attack category per flow on validation, with and without TTL
multiclass:
	uv run python -m nids.multiclass

# Day 5 figure: row-normalised confusion matrix of the best multi-class model
confusion-figure:
	uv run python scripts/confusion_figure.py reports/multiclass_validation.json lightgbm_weighted ttl reports/figures/05_confusion.png

# Day 6: anomaly detectors fitted on normal flows only vs supervised LightGBM, at 1% FPR
anomaly:
	uv run python -m nids.anomaly

# Day 6: supervised LightGBM refitted without each attack category, recall on that category
unseen:
	uv run python -m nids.unseen

# Day 7: SHAP importance and top reasons per category, LightGBM with and without TTL
explain:
	uv run python -m nids.explain

# Day 7 figure: mean |SHAP| with vs without TTL
importance-figure:
	uv run python scripts/importance_figure.py reports/shap_validation.json reports/figures/07_importance.png

# Day 9: score the official test file, once (refuses if reports/test_results.json exists)
final:
	uv run python -m nids.final

# Day 9: where the test false alarms come from (analysis only; same model and threshold as final)
test-false-alarms:
	uv run python scripts/test_false_alarms.py reports/test_false_alarms.json reports/figures/09_test_dload.png

# Follow-up to day 9: 1% threshold set again on n normal test flows, measured on the others
recalibrate:
	uv run python -m nids.recalibrate

# Day 8: replay the validation flows as live alerts, on http://127.0.0.1:8501 (fits the model first, about a minute)
dashboard:
	uv run streamlit run app/dashboard.py
