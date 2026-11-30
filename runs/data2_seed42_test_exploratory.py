"""EXPLORATORY: score data2 seed 42 on the test split AFTER seed 1's test result was seen.

Requested by the user on 2026-11-11. Because this run is chosen after looking at test results,
its test numbers are not an unbiased final score: if seed 42 is picked because it does better
here, that choice is tuned on test and needs confirmation on new cats. Threshold is still set on
validation only (same rule as calibrate_and_export.py). Nothing is exported.
Writes results/exploratory_test_data2_dinov2_lr3e-05_seed42.json.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibrate_and_export import at_threshold, calibrate, single_reference  # noqa: E402
from config import RESULTS_DIR  # noqa: E402
from evaluate import Evaluator, evaluate, load_model, print_table  # noqa: E402

out = RESULTS_DIR / "exploratory_test_data2_dinov2_lr3e-05_seed42.json"
if out.exists():
    sys.exit(f"{out.name} exists")
device = "cuda"
model = load_model(str(ROOT / "runs" / "data2_dinov2_lr3e-05_seed42" / "best.pt")).to(device)
val = Evaluator("pawsadaan", "validation")
val_sim, val_same = single_reference(val, val.similarities(model, device))
threshold = calibrate(val_sim, val_same, 0.01)
val_at = at_threshold(val_sim, val_same, threshold)
test = Evaluator("pawsadaan", "test")
sim = test.similarities(model, device)
metrics = evaluate(sim, test.queries, test.gallery)
test_at = at_threshold(*single_reference(test, sim), threshold)
print(f"threshold {threshold:.4f} (validation)")
print_table("data2 seed 42 on TEST (exploratory, chosen after seeing seed 1's test result)", metrics)
print(f"test at validation threshold: {json.dumps(test_at)}")
out.write_text(json.dumps(dict(model="data2_dinov2_lr3e-05_seed42", status="exploratory",
                               note=__doc__.strip(), threshold=threshold, validation_at_threshold=val_at,
                               test_at_threshold=test_at, test_metrics=metrics), indent=2) + "\n",
               encoding="utf-8")
