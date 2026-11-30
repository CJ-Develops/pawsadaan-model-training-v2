"""How often does a volunteer see a WRONG match? Per-report false-alarm rate vs threshold.

The deployed thresholds are calibrated per PAIR (1% of wrong pairs pass). But one volunteer photo
is compared with ~50 earlier reports and with every cat profile, so the chance that at least one
wrong photo passes is much higher (1 - 0.99^50 ~ 40%). This measures, on VALIDATION cats:

  report check  : query vs 50 random single photos of OTHER cats (+ one photo of its own cat)
                  false alarm = best wrong photo >= thr ; caught = own photo >= thr
  profile check : query vs every cat in the gallery (19 val + 49 decoy cats), each by its best of
                  up to 5 photos ; false alarm = best wrong cat >= thr ; caught = own cat >= thr

    python deploy/alarm_rate.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import Evaluator, load_model  # noqa: E402

MODELS = {"v1": "runs/data2_v1_reference/best.pt", "v2 (seed 42)": "runs/data2_dinov2_lr3e-05_seed42/best.pt"}
REPORTS, TRIALS, K = 50, 20, 5
THRESHOLDS = [0.47, 0.5165, 0.5357, 0.575, 0.65, 0.715]

ev = Evaluator("pawsadaan", sys.argv[1] if len(sys.argv) > 1 else "validation")
q = np.array([r["identity"] for r in ev.queries]); g = np.array([r["identity"] for r in ev.gallery])
cols = defaultdict(list)
for i, c in enumerate(g):
    cols[c].append(i)
cats = np.array(sorted(cols))
rng = np.random.default_rng(0)

for name, path in MODELS.items():
    sim = ev.similarities(load_model(str(ROOT / path)).to("cuda"), "cuda")
    # profile check (best of up to K photos per cat)
    cat_sim = np.stack([sim[:, cols[c][:K]].max(axis=1) for c in cats], axis=1)
    own = cat_sim[np.arange(len(q)), np.searchsorted(cats, q)]
    wrong_best = np.where(q[:, None] == cats[None, :], -1, cat_sim).max(axis=1)
    # report check (single photos, 50 random wrong earlier reports + one own photo)
    report_own, report_wrong = [], []
    for i, cat in enumerate(q):
        mine = np.array(cols[cat]); others = np.flatnonzero(g != cat)
        for _ in range(TRIALS):
            report_own.append(sim[i, rng.choice(mine)])
            report_wrong.append(sim[i, rng.choice(others, REPORTS, replace=False)].max())
    report_own, report_wrong = np.array(report_own), np.array(report_wrong)
    print(f"\n{name} on {ev.split}: {len(q)} volunteer photos, {len(cats)} cats in the profile check")
    print(f"{'threshold':>10} | {'profile check: caught':>22} {'wrong cat shown':>16} | "
          f"{'report check: caught':>21} {'wrong report shown':>19}")
    for t in THRESHOLDS:
        print(f"{t:>10.4f} | {np.mean(own >= t):>22.1%} {np.mean(wrong_best >= t):>16.1%} | "
              f"{np.mean(report_own >= t):>21.1%} {np.mean(report_wrong >= t):>19.1%}")
    for target in (0.10, 0.05):
        tp = np.quantile(wrong_best, 1 - target); tr = np.quantile(report_wrong, 1 - target)
        print(f"  wrong match shown for <= {target:.0%} of photos: profile thr {tp:.4f} (caught {np.mean(own >= tp):.1%}), "
              f"report thr {tr:.4f} (caught {np.mean(report_own >= tr):.1%})")
