#!/usr/bin/env python3
"""
Per-grade metrics on the held-out test set (Reviewer 2, comment 10).

For each reference grade (A-E): number of products, recall (share of products of that grade
recovered), precision (share of products assigned that grade that truly have it), and F1, for
the two-stage model, the strongest deterministic baseline (category-mean imputation), zero
substitution, the direct classifier, and the operator's ingredient-based estimate; macro-averaged
F1 across the five grades; and the direction of errors (more or less favorable grade). Computed
for all held-out products and for the FVL-dependent products (grade at FVL 0 differs from grade
at FVL 100), which, unlike the FVL-sensitive subgroup, can be identified without the FVL value.
Intervals: product-level bootstrap, 2,000 resamples, seed 42.

Run: python scripts/per_grade_metrics.py   (after fvl_strata.py, operator_paired_comparison.py)
Reads data/strata_test_predictions.parquet, data/paired_predictions.parquet
Writes data/per_grade_metrics.json
"""
import sys, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

RNG, B = 42, 2000
rng = np.random.default_rng(RNG)
GR = list("abcde")
T = pd.read_parquet("data/strata_test_predictions.parquet")
P = pd.read_parquet("data/paired_predictions.parquet")
P = P[P.in_reported_test_set].drop_duplicates("code").set_index("code")
T["pred: Operator estimate"] = T.code.map(P.grade_from_operator_estimate.str.lower())
assert T["pred: Operator estimate"].notna().all()
assert (T.code.map(P.reference_grade.str.lower()) == T.reference_grade).all()
ARMS = {"Two-stage model": "pred: Full model (two-stage)", "Category-mean imputation": "pred: Category-mean imputation",
        "Zero substitution": "pred: Zero substitution", "Direct classifier (D3)": "pred: Direct classifier (D3)",
        "Operator estimate": "pred: Operator estimate"}
dep = (T.grade_at_fvl_0 != T.grade_at_fvl_100).values
ref = T.reference_grade.values


def per_grade(y, p):
    out = {}
    for g in GR:
        tp = np.sum((y == g) & (p == g)); n_true = np.sum(y == g); n_pred = np.sum(p == g)
        rec = tp / n_true if n_true else np.nan
        pre = tp / n_pred if n_pred else np.nan
        f1 = 2 * pre * rec / (pre + rec) if n_true and n_pred and (pre + rec) > 0 else (0.0 if n_true else np.nan)
        out[g] = (n_true, rec, pre, f1)
    return out


def macro_f1(y, p):
    f = [v[3] for v in per_grade(y, p).values() if not np.isnan(v[3])]
    return float(np.mean(f))


OUT = {"bootstrap": B, "seed": RNG}
for sname, m in (("all", np.ones(len(T), bool)), ("fvl_dependent", dep)):
    y = ref[m]; n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    R = {"n": int(n), "grades": {}, "macro_f1": {}, "error_direction": {}}
    for arm, col in ARMS.items():
        p = T[col].values[m]
        pg = per_grade(y, p)
        bs = np.array([[v[1] for v in per_grade(y[ix], p[ix]).values()] for ix in idx[:B]])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        for k, g in enumerate(GR):
            R["grades"].setdefault(g.upper(), {"n": int(pg[g][0])})[arm] = {
                "recall": float(pg[g][1]), "recall_lo": float(lo[k]), "recall_hi": float(hi[k]),
                "precision": float(pg[g][2]), "f1": float(pg[g][3])}
        mf = np.array([macro_f1(y[ix], p[ix]) for ix in idx])
        R["macro_f1"][arm] = {"est": macro_f1(y, p), "lo": float(np.percentile(mf, 2.5)),
                              "hi": float(np.percentile(mf, 97.5))}
        gi = lambda a: np.array([GR.index(x) for x in a])
        d = gi(p) - gi(y)
        R["error_direction"][arm] = {"correct": float(np.mean(d == 0)), "more_favorable": float(np.mean(d < 0)),
                                     "less_favorable": float(np.mean(d > 0)), "off_by_2_or_more": float(np.mean(np.abs(d) >= 2))}
    # paired macro-F1 difference, two-stage model minus category-mean imputation
    pm, pc = T[ARMS["Two-stage model"]].values[m], T[ARMS["Category-mean imputation"]].values[m]
    dd = np.array([macro_f1(y[ix], pm[ix]) - macro_f1(y[ix], pc[ix]) for ix in idx])
    R["macro_f1_difference_vs_category_mean"] = {"est": macro_f1(y, pm) - macro_f1(y, pc),
                                                 "lo": float(np.percentile(dd, 2.5)), "hi": float(np.percentile(dd, 97.5))}
    OUT[sname] = R
    print(f"\n=== {sname} (n={n}) ===")
    for g, row in R["grades"].items():
        print(f"  {g} n={row['n']:5d} " + "  ".join(
            f"{a[:10]} R{row[a]['recall']:.3f} P{row[a]['precision']:.3f}" for a in ARMS))
    print("  macro-F1:", {a: round(v["est"], 3) for a, v in R["macro_f1"].items()},
          "diff vs category-mean", {k: round(v, 3) for k, v in R["macro_f1_difference_vs_category_mean"].items()})
    print("  error direction (two-stage):", {k: round(v, 3) for k, v in R["error_direction"]["Two-stage model"].items()})
json.dump(OUT, open("data/per_grade_metrics.json", "w", encoding="utf-8"), indent=1)
print("[written] data/per_grade_metrics.json")
