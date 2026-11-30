"""Multi-photo matching (option C, up to 5 photos per cat): calibrate on validation, test ONCE.

Setup fixed with the user on 2026-11-11 BEFORE this run: each cat is represented by up to 5
reference photos (its first 5 gallery photos in evaluate.py's hash-stable order; for
different-day cats these come from the earlier day), cat score = best of those photos.
Threshold per model = highest recall at cat-level false-match rate <= 1% on VALIDATION.
Test is then scored once with those thresholds, against today's setup (v1, 1 photo, 0.5165).

  * v1  k=5 : clean result (v1 is locked; k and threshold decided without the test split).
  * seed42 k=5 : seed 42 was picked after seeing test results -> exploratory, see CLAUDE.md.
Paired cat-bootstrap 95% CIs vs today's setup. Writes results/final_test_multiref_k5.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import RESULTS_DIR, SEED  # noqa: E402
from evaluate import Evaluator, load_model  # noqa: E402

K = 5
OUT = RESULTS_DIR / "final_test_multiref_k5.json"
if OUT.exists():
    sys.exit(f"{OUT.name} exists: this setup was already tested")
CKPT = {"v1": "runs/data2_v1_reference/best.pt", "seed42": "runs/data2_dinov2_lr3e-05_seed42/best.pt"}
V1_DEPLOYED = 0.5165491104125977
SETUPS = [("today: v1, 1 photo", "v1", 1), ("v1, up to 5 photos", "v1", K),
          ("seed42, up to 5 photos", "seed42", K)]


def cat_scores(ev, sim, k):
    g = np.array([r["identity"] for r in ev.gallery]); q = np.array([r["identity"] for r in ev.queries])
    cols = defaultdict(list)
    for i, c in enumerate(g):
        cols[c].append(i)
    cats = np.array(sorted(cols))
    cs = np.stack([sim[:, cols[c][:k]].max(axis=1) for c in cats], axis=1)
    same = np.zeros_like(cs, bool); same[np.arange(len(q)), np.searchsorted(cats, q)] = True
    return cs, same, q


def calibrate(cs, same):
    fpr, tpr, thr = roc_curve(same.ravel(), cs.ravel())
    ok = np.flatnonzero(fpr <= 0.01)
    return float(thr[ok[np.argmax(tpr[ok])]])


def per_query(cs, same, thr):
    own = cs[same]
    wrong_best = np.where(same, -np.inf, cs).max(axis=1)
    return dict(found=(own >= thr).astype(float), top1=(own > wrong_best).astype(float),
                false_flag=(wrong_best >= thr).astype(float),
                wrong_pass=((cs >= thr) & ~same).sum(axis=1).astype(float),
                wrong_total=(~same).sum(axis=1).astype(float))


def summary(pq, rows):
    return dict(found=pq["found"][rows].mean(), top1=pq["top1"][rows].mean(),
                false_flag=pq["false_flag"][rows].mean(),
                false_match_rate=pq["wrong_pass"][rows].sum() / pq["wrong_total"][rows].sum())


val, test = Evaluator("pawsadaan", "validation"), Evaluator("pawsadaan", "test")
sims = {}
for name, path in CKPT.items():
    model = load_model(str(ROOT / path)).to("cuda")
    sims[name] = (val.similarities(model, "cuda"), test.similarities(model, "cuda"))
    del model

results, pq = {}, {}
for label, name, k in SETUPS:
    if label.startswith("today"):
        thr = V1_DEPLOYED
        val_at = None
    else:
        vcs, vsame, _ = cat_scores(val, sims[name][0], k)
        thr = calibrate(vcs, vsame)
        val_at = {m: round(float(v), 4) for m, v in summary(per_query(vcs, vsame, thr), slice(None)).items()}
    tcs, tsame, q = cat_scores(test, sims[name][1], k)
    pq[label] = per_query(tcs, tsame, thr)
    results[label] = dict(model=name, photos_per_cat=k, threshold=round(thr, 4), validation=val_at)

groups = np.array([r["group"] for r in test.queries])
cats = np.unique(q)
rows_of = {c: np.flatnonzero(q == c) for c in cats}
rng = np.random.default_rng(SEED)
boot = [np.concatenate([rows_of[c] for c in rng.choice(cats, len(cats))]) for _ in range(1000)]
base = SETUPS[0][0]
print(f"TEST (once): {len(q)} query photos, {len(cats)} cats, vs "
      f"{len(np.unique([r['identity'] for r in test.gallery]))} gallery cats (incl. decoys)")
for label, _, _ in SETUPS:
    r = results[label]
    r["test"] = {m: round(float(v), 4) for m, v in summary(pq[label], slice(None)).items()}
    r["test_different_day"] = {m: round(float(v), 4)
                               for m, v in summary(pq[label], groups == "cross_session").items()}
    r["test_ci95"] = {}
    for m in ("found", "top1"):
        vals = [pq[label][m][b].mean() for b in boot]
        r["test_ci95"][m] = [round(float(x), 4) for x in np.percentile(vals, [2.5, 97.5])]
        if label != base:
            gaps = [pq[label][m][b].mean() - pq[base][m][b].mean() for b in boot]
            r.setdefault("gap_vs_today", {})[m] = dict(
                gap=round(float(pq[label][m].mean() - pq[base][m].mean()), 4),
                ci95=[round(float(x), 4) for x in np.percentile(gaps, [2.5, 97.5])])
    t, d = r["test"], r["test_different_day"]
    print(f"\n{label}  (threshold {r['threshold']})")
    print(f"  matches found {t['found']:.3f} {r['test_ci95']['found']}  right cat first {t['top1']:.3f} "
          f"{r['test_ci95']['top1']}  false-match rate {t['false_match_rate']:.4f}  "
          f"reports with a wrong cat flagged {t['false_flag']:.3f}")
    print(f"  different-day only: found {d['found']:.3f}  right cat first {d['top1']:.3f}")
    if "gap_vs_today" in r:
        print(f"  vs today: {r['gap_vs_today']}")
OUT.write_text(json.dumps(dict(note=__doc__.strip(), setups=results), indent=2) + "\n", encoding="utf-8")
print(f"\n-> {OUT.relative_to(ROOT)}")
