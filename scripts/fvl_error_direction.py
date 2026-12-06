#!/usr/bin/env python3
"""
Direction of the FVL and grade errors across the whole FVL-dependent population (Reviewer 2, comment 16).

Within the overestimation-exposed stratum every grade error is an overestimate by construction, and within
the FVL-sensitive subgroup every error that zero substitution makes is an underestimate, so neither stratum
alone says whether an estimator leans toward leniency. This script reports, for the reported two-stage model
and for the operator's ingredient-based estimate, the signed FVL error (estimate minus entered value) and
the direction of every grade error, over all FVL-dependent products and by stratum, on the reported held-out
test set and out of fold under product-level and brand-grouped cross-validation.

Run from "raw data": PYTHONPATH=scripts python scripts/fvl_error_direction.py
Reads data/paired_predictions.parquet, data/product_groups.parquet; writes data/fvl_error_direction.json
"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

B, SEED = 2000, 42
GR = "abcde"
P = pd.read_parquet("data/paired_predictions.parquet")
G = pd.read_parquet("data/product_groups.parquet")
assert (G.code.values == P.code.astype(str).values).all()
CLU = pd.factorize(G.recipe_family_or_packer.values)[0]
gi = lambda s: s.str.lower().map(GR.index).values
ref, g0, g100 = gi(P.reference_grade), gi(P.grade_at_fvl_0), gi(P.grade_at_fvl_100)
y = P.declared_fvl.values.astype(float)
DEP = g0 != g100
SENS = DEP & (ref != g0)
EXP = DEP & (ref == g0)
assert (P.stratum.values[SENS] == "FVL-sensitive").all() and (P.stratum.values[EXP] == "Overestimation-exposed").all()
op = np.clip(P.operator_estimate_fvl.values.astype(float), 0, 100)  # stored values above 100 (or below 0) are clipped to the admissible range, as the model's are
op_grade = gi(P.grade_from_operator_estimate)


def boot(vals, rows, seed=SEED):
    """Mean of vals over rows with a percentile interval from a bootstrap over clusters of related products."""
    rows = np.flatnonzero(rows); v = vals[rows].astype(float)
    cl = pd.factorize(CLU[rows])[0]; k = cl.max() + 1
    s, m = np.bincount(cl, v, k), np.bincount(cl, None, k)
    rng = np.random.RandomState(seed); out = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.randint(0, k, k), minlength=k)
        out[b] = (w * s).sum() / (w * m).sum()
    return {"est": float(v.mean()), "lo": float(np.percentile(out, 2.5)), "hi": float(np.percentile(out, 97.5))}


def describe(fvl, grade, rows):
    ok = ~np.isnan(fvl)
    e = np.where(ok, fvl - y, np.nan)
    fav, unf = (grade < ref).astype(float), (grade > ref).astype(float)
    d = {"n": int(rows.sum()), "n_with_estimate": int((rows & ok).sum()),
         "signed_fvl_error": boot(np.nan_to_num(e), rows & ok),
         "median_signed_fvl_error": float(np.median(e[rows & ok])),
         "share_over": float((e[rows & ok] > 0).mean()), "share_under": float((e[rows & ok] < 0).mean()),
         "share_exact": float((e[rows & ok] == 0).mean()),
         "misgraded": int((grade[rows] != ref[rows]).sum()),
         "more_favorable": boot(fav, rows), "less_favorable": boot(unf, rows),
         "more_minus_less_favorable": boot(fav - unf, rows)}
    mg = rows & (grade != ref)
    d["share_of_errors_more_favorable"] = float(fav[mg].mean()) if mg.any() else None
    return d


EV = {"held-out test set": (P.in_reported_test_set.values.astype(bool), P.model_fvl_heldout, P.grade_from_model_heldout),
      "product-level cross-validation": (np.ones(len(P), bool), P.model_fvl_cv, P.grade_from_model_cv),
      "brand-grouped cross-validation": (np.ones(len(P), bool), P.model_fvl_brandcv, P.grade_from_model_brandcv)}
OUT = {"bootstrap": B, "seed": SEED}
for ev, (rows, mf, mg) in EV.items():
    OUT[ev] = {}
    for pop, m in (("fvl_dependent", DEP), ("fvl_sensitive", SENS), ("overestimation_exposed", EXP)):
        OUT[ev][pop] = {"Two-stage model": describe(mf.values.astype(float), gi(mg), rows & m),
                        "Operator estimate": describe(op, op_grade, rows & m)}
    x = OUT[ev]["fvl_dependent"]["Two-stage model"]
    print(f"{ev:32} FVL-dependent n={x['n']:,}: signed FVL error {x['signed_fvl_error']['est']:+.2f} "
          f"[{x['signed_fvl_error']['lo']:+.2f}, {x['signed_fvl_error']['hi']:+.2f}]  over {x['share_over']:.3f} "
          f"under {x['share_under']:.3f}  more favorable {x['more_favorable']['est']:.3f} less "
          f"{x['less_favorable']['est']:.3f} (diff {x['more_minus_less_favorable']['est']:+.3f} "
          f"[{x['more_minus_less_favorable']['lo']:+.3f}, {x['more_minus_less_favorable']['hi']:+.3f}])")
    for pop in ("fvl_sensitive", "overestimation_exposed"):
        x = OUT[ev][pop]["Two-stage model"]
        print(f"   {pop:24} n={x['n']:,} signed {x['signed_fvl_error']['est']:+.2f}  misgraded {x['misgraded']}  "
              f"more fav {x['more_favorable']['est']:.3f} less {x['less_favorable']['est']:.3f}")
json.dump(OUT, open("data/fvl_error_direction.json", "w", encoding="utf-8"), indent=1)
print("[written] data/fvl_error_direction.json")
