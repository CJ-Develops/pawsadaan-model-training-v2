"""Score the deployed v1 model on the NEW test split, at its deployed threshold (0.5165).

v1 is locked (exported 2026-09-25); nothing is tuned here. This gives the fair v1-vs-v2
comparison on the same 20 test cats. Writes results/final_test_data2_v1_reference.json.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibrate_and_export import at_threshold, single_reference  # noqa: E402
from config import RESULTS_DIR  # noqa: E402
from evaluate import Evaluator, evaluate, load_model, print_table  # noqa: E402

V1_THRESHOLD = json.loads((ROOT / "exports" / "dinov2-vits14-arcface-pawsadaan-v1.json")
                          .read_text(encoding="utf-8"))["match_threshold"]
out = RESULTS_DIR / "final_test_data2_v1_reference.json"
if out.exists():
    sys.exit(f"{out.name} exists: v1 was already scored on this test split")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(str(ROOT / "runs" / "data2_v1_reference" / "best.pt")).to(device)
test = Evaluator("pawsadaan", "test")
sim = test.similarities(model, device)
metrics = evaluate(sim, test.queries, test.gallery)
at = at_threshold(*single_reference(test, sim), V1_THRESHOLD)
print_table("v1 (deployed) on the new pawsadaan TEST split", metrics)
print(f"test at v1's deployed threshold {V1_THRESHOLD:.4f}: {json.dumps(at)}")
out.write_text(json.dumps(dict(model="dinov2-vits14-arcface-pawsadaan-v1 (runs/data2_v1_reference)",
                               threshold=V1_THRESHOLD, threshold_source="deployed v1 bundle (old validation)",
                               test_at_threshold=at, test_metrics=metrics), indent=2) + "\n",
               encoding="utf-8")
print(f"-> {out.relative_to(ROOT)}")
