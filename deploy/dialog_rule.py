"""What the volunteer actually sees: the TOP match is shown when it passes the rule.

For each volunteer photo the dialog shows the single best candidate if it passes:
  rule A: top score >= t
  rule B: top score >= t AND top - second best >= m   (the top cat must stand out)
Outcomes per photo: correct (top is its own cat), wrong (top is another cat), nothing shown.
Profile check: candidates = cats (best of up to 5 photos). Report check: 50 random earlier
reports of other cats + 1 photo of its own cat (when present).
Thresholds are chosen on validation (target: wrong <= 10% / 5% of photos), then applied to test.

    python deploy/dialog_rule.py runs/data2_dinov2_lr3e-05_seed42/best.pt
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import Evaluator, load_model  # noqa: E402

K, REPORTS, TRIALS = 5, 50, 20
MARGINS = [0, 0.02, 0.05, 0.08, 0.10]


def candidate_sets(split, model):
    ev = Evaluator("pawsadaan", split)
    sim = ev.similarities(model, "cuda")
    q = np.array([r["identity"] for r in ev.queries]); g = np.array([r["identity"] for r in ev.gallery])
    cols = defaultdict(list)
    for i, c in enumerate(g):
        cols[c].append(i)
    cats = np.array(sorted(cols))
    cat_sim = np.stack([sim[:, cols[c][:K]].max(axis=1) for c in cats], axis=1)
    profile = [(cat_sim[i], cats == q[i]) for i in range(len(q))]
    rng = np.random.default_rng(0)
    report = []
    for i, cat in enumerate(q):
        mine, others = np.array(cols[cat]), np.flatnonzero(g != cat)
        for _ in range(TRIALS):
            idx = np.concatenate([[rng.choice(mine)], rng.choice(others, REPORTS, replace=False)])
            report.append((sim[i, idx], np.arange(len(idx)) == 0))
    return profile, report


def shown(scores, t, m):
    order = np.argsort(-scores)
    top, second = scores[order[0]], scores[order[1]]
    return order[0] if top >= t and top - second >= m else None


def outcome(sets, t, m):
    """(correct, wrong) when the cat IS in the system, and wrong when it is NOT (own removed)."""
    correct = wrong = absent_wrong = 0
    for scores, own in sets:
        hit = shown(scores, t, m)
        if hit is not None:
            correct += own[hit]; wrong += not own[hit]
        absent_wrong += shown(scores[~own], t, m) is not None
    n = len(sets)
    return correct / n, max(wrong / n, absent_wrong / n), absent_wrong / n


def choose(sets, target):
    """Rules whose wrong rate (cat present or absent) <= target; keep the one with most correct."""
    best = None
    for m in MARGINS:
        for t in np.arange(0.40, 0.95, 0.005):
            c, w, _ = outcome(sets, t, m)
            if w <= target:
                if best is None or c > best[2]:
                    best = (round(float(t), 3), m, c, w)
                break
    return best


model = load_model(sys.argv[1]).to("cuda")
val, test = candidate_sets("validation", model), candidate_sets("test", model)
for kind, i in (("profile check (cats, best of 5)", 0), ("report check (50 earlier reports)", 1)):
    print(f"\n{kind}")
    for target in (0.10, 0.05):
        for label, margins in (("threshold only", [0]), ("threshold + margin", MARGINS)):
            saved = MARGINS[:]
            MARGINS[:] = margins
            t, m, c, w = choose(val[i], target)
            MARGINS[:] = saved
            tc, tw, ta = outcome(test[i], t, m)
            print(f"  wrong <= {target:.0%} on val, {label:18s}: t={t:.3f} m={m:.2f} | "
                  f"val correct {c:.1%} worst wrong {w:.1%} | test correct {tc:.1%} worst wrong {tw:.1%} "
                  f"(new cat: {ta:.1%})")
    for t, m, label in ((0.5165, 0, "today's v1 setting"), (0.5357, 0, "v2 1%-pair setting")):
        c, w, a = outcome(val[i], t, m)
        print(f"  {label:22s} t={t:.4f}: val correct {c:.1%}, wrong when cat known {w:.1%} / new cat {a:.1%}")
