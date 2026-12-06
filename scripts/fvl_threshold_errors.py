#!/usr/bin/env python3
"""
Is the predicted FVL value rounded before scoring, and how many grade errors lie near an
FVL threshold (Reviewer 2, comment 2)?

The two-stage pipeline clips the predicted value to 0-100 and passes it to the scorer
unrounded; the 2023 algorithm awards FVL points when the value strictly exceeds 40, 60
or 80 (general foods and beverages alike, with different points per band). This script

  1. describes the granularity of the declared values (the reference) and how many sit
     exactly on a threshold, where the strict inequality matters;
  2. rescoring with the prediction rounded to a whole percentage, as FVL is printed on
     labels: how many grades change, and the accuracy before and after;
  3. for every grade error of the model, the threshold(s) between the declared and the
     predicted value, and how far each of the two lay from that threshold; an error is
     "near" a threshold if the declared value lies within k percentage points of the
     threshold that was crossed (k = 2, 5, 10), and a "narrow miss" if the absolute FVL
     error is itself at most k. The base rate of declared values within k points of any
     threshold is given for comparison.
Evaluated on the held-out test set and on the out-of-fold predictions of product-level and
brand-grouped 4-fold cross-validation (all 12,565 products).

Run: PYTHONPATH=scripts python scripts/fvl_threshold_errors.py
Needs data/declared_dataset.parquet and data/paired_predictions.parquet
(operator_paired_comparison.py; predictions stored to 2 decimals, checked below).
Writes data/fvl_threshold_errors.json
"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

THR = np.array([40.0, 60.0, 80.0])
KS = (2, 5, 10)
df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
t = pd.read_parquet("data/paired_predictions.parquet")
assert (t.code.values == df.code.values).all()
# keep the stored dtype (float32): the reference grades were computed on these values
X = [df[c].values for c in ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]]
FL = [flags_from_categories(ct, sw) for ct, sw in zip(df.categories_tags, df.sweet)]


def grade(i, v):
    r = [col[i] for col in X]
    x = NutriInput(energy=r[0], sugars=r[1], saturated_fat=r[2], fat=r[3], salt=r[4],
                   fiber=r[5], proteins=r[6], fvl=float(v), **FL[i])
    f = FL[i]
    return compute_grade_2023(compute_score_2023(x)["score"], f["is_beverage"], f["is_water"],
                              f["is_fat_oil_nuts_seeds"]).upper()


y = df.fvl_declared.values.astype(float)
ref = t.reference_grade.values
S1 = (t.stratum == "FVL-sensitive").values
DEP = (t.stratum != "FVL-invariant").values
gy = np.array([grade(i, y[i]) for i in range(len(y))])
assert (gy == ref).all(), f"reference grade not reproduced for {(gy != ref).sum()}"
OUT = {"thresholds": THR.tolist(), "rule": "points awarded when FVL > threshold (strict)"}

# ---- 1. granularity of the reference values -----------------------------------------
OUT["declared"] = dict(
    n=int(len(y)), integer_pct=float(100 * np.mean(y == np.round(y))),
    one_decimal_pct=float(100 * np.mean(np.isclose(y * 10, np.round(y * 10)))),
    exactly_on_threshold=int(np.isin(y, THR).sum()),
    exactly_on_threshold_by_value={str(int(v)): int((y == v).sum()) for v in THR},
    within_k_of_any_threshold_pct={str(k): float(100 * np.mean(
        np.min(np.abs(y[:, None] - THR[None, :]), axis=1) <= k)) for k in KS},
    within_k_of_any_threshold_pct_dependent={str(k): float(100 * np.mean(
        np.min(np.abs(y[DEP][:, None] - THR[None, :]), axis=1) <= k)) for k in KS})
print("declared:", OUT["declared"], flush=True)

# ---- 2 and 3, per evaluation set ------------------------------------------------------
OUT["sets"] = {}
for key, label, mask in (("heldout", "held-out test set", t.in_reported_test_set.values),
                         ("cv", "product-level cross-validation", np.ones(len(t), bool)),
                         ("brandcv", "brand-grouped cross-validation", np.ones(len(t), bool))):
    rows = np.where(mask)[0]
    h = t[f"model_fvl_{key}"].values.astype(float)
    g_stored = t[f"grade_from_model_{key}"].values
    g_2dp = np.array([grade(i, h[i]) for i in rows])
    g_int = np.array([grade(i, np.floor(h[i] + 0.5)) for i in rows])
    stored_mismatch = int((g_2dp != g_stored[rows]).sum())
    r_, s1 = ref[rows], S1[rows]
    g_base = g_stored[rows]      # the stored grades used in every other table
    ok, ok_int = g_base == r_, g_int == r_
    res = dict(n=int(len(rows)), n_sensitive=int(s1.sum()),
               stored_2dp_grade_mismatch=stored_mismatch,
               rounding=dict(
                   grades_changed=int((g_int != g_base).sum()),
                   grades_changed_pct=float(100 * np.mean(g_int != g_base)),
                   corrected=int((~ok & ok_int).sum()), broken=int((ok & ~ok_int).sum()),
                   acc=float(ok.mean()), acc_rounded=float(ok_int.mean()),
                   acc_sensitive=float(ok[s1].mean()), acc_sensitive_rounded=float(ok_int[s1].mean())))
    # errors and the thresholds crossed, on the stored grades used in every other table: the stored
    # FVL column is rounded to two decimals, so a value stored as exactly 40.00 can come from a prediction
    # just above the threshold, and regrading the rounded value would move the product
    err = np.where(~ok)[0]
    yy, hh = y[rows][err], h[rows][err]
    crossed = (yy[:, None] > THR[None, :]) != (hh[:, None] > THR[None, :])
    assert crossed.any(axis=1).all(), "an error with no FVL threshold crossed"
    dd = np.where(crossed, np.abs(yy[:, None] - THR[None, :]), np.inf).min(axis=1)
    dp = np.where(crossed, np.abs(hh[:, None] - THR[None, :]), np.inf).min(axis=1)
    ae = np.abs(hh - yy)
    over = hh > yy
    on_thr = np.isin(yy, THR)
    es1 = s1[err]

    def share(m, sub=slice(None)):
        return dict(n=int(m[sub].sum()), pct=float(100 * m[sub].mean()) if m[sub].size else None)

    res["errors"] = dict(
        n=int(len(err)), n_sensitive=int(es1.sum()),
        overestimates=share(over), multiple_thresholds_crossed=share(crossed.sum(axis=1) > 1),
        declared_exactly_on_threshold=share(on_thr),
        declared_within_k={str(k): share(dd <= k) for k in KS},
        predicted_within_k={str(k): share(dp <= k) for k in KS},
        narrow_miss_within_k={str(k): share(ae <= k) for k in KS},
        declared_within_k_sensitive={str(k): share(dd <= k, es1) for k in KS},
        narrow_miss_within_k_sensitive={str(k): share(ae <= k, es1) for k in KS},
        median_distance_declared=float(np.median(dd)), median_distance_predicted=float(np.median(dp)),
        median_abs_fvl_error=float(np.median(ae)),
        base_rate_declared_within_k_pct={str(k): float(100 * np.mean(
            np.min(np.abs(y[rows][:, None] - THR[None, :]), axis=1) <= k)) for k in KS},
        base_rate_declared_within_k_pct_dependent={str(k): float(100 * np.mean(
            np.min(np.abs(y[rows][DEP[rows]][:, None] - THR[None, :]), axis=1) <= k)) for k in KS})
    OUT["sets"][label] = res
    e = res["errors"]
    print(f"{label}: n={res['n']:,} errors={e['n']} (sensitive {e['n_sensitive']}); stored mismatch "
          f"{stored_mismatch}; rounding changed {res['rounding']['grades_changed']} "
          f"(+{res['rounding']['corrected']}/-{res['rounding']['broken']}); declared within 5: "
          f"{e['declared_within_k']['5']}; narrow miss 5: {e['narrow_miss_within_k']['5']}; "
          f"base5 {e['base_rate_declared_within_k_pct']['5']:.1f}%", flush=True)

with open("data/fvl_threshold_errors.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
print("[written] data/fvl_threshold_errors.json")
