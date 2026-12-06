#!/usr/bin/env python3
"""
Record check of entered FVL values (Reviewer 2, comment 11): analysis.

Two independent passes (A and B) determined the FVL value of 250 randomly drawn products of the
modeling sample from the recorded ingredient statement under the 2023 definition, blinded to the
entered value and to the operator's estimate (entered_value_check_sample.py; rules RULES.md). The
reference value is the mean of the two passes; where the passes differ in FVL point band or by more
than 10 points, the adjudicated value (adjudication.tsv) is used. The entered value is then compared
with the reference: absolute difference, FVL point band, and the grade the official algorithm
returns from each. The operator's estimate is compared with the same reference.

Run: python scripts/entered_value_check_analysis.py
Reads ../Entered_value_check/rater{A,B}/batch_*.tsv, ../Entered_value_check/adjudication.tsv,
      data/entered_check_key.parquet, data/declared_dataset.parquet
Writes data/entered_value_check.json, ../Entered_value_check/needs_adjudication.tsv
"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from nutriscore_2023 import NutriInput, flags_from_categories, compute_score_2023, compute_grade_2023

D = "../Entered_value_check"
GR = "abcde"


def load(r):
    fs = sorted(glob.glob(f"{D}/rater{r}/batch_*.tsv"))
    x = pd.concat([pd.read_csv(f, sep="\t", dtype=str, quoting=3).fillna("") for f in fs], ignore_index=True)
    x.columns = [c.strip() for c in x.columns]
    x["sample_id"] = x.sample_id.str.strip()
    assert x.sample_id.is_unique, f"pass {r}: duplicate IDs"
    x["fvl_pct"] = pd.to_numeric(x.fvl_pct.str.replace(",", ".").str.strip(), errors="coerce")
    x["verifiable"] = x.verifiable.str.strip().str.upper()
    return x.set_index("sample_id")


K = pd.read_parquet("data/entered_check_key.parquet").set_index("check_id")
A, B = load("A"), load("B")
assert set(A.index) == set(K.index) == set(B.index), "both passes must cover all 250 products"
both = [i for i in K.index if A.loc[i, "verifiable"] == "Y" and B.loc[i, "verifiable"] == "Y"
        and pd.notna(A.loc[i, "fvl_pct"]) and pd.notna(B.loc[i, "fvl_pct"])]
a, b = A.loc[both, "fvl_pct"].values, B.loc[both, "fvl_pct"].values
band = lambda v: np.select([np.asarray(v) > 80, np.asarray(v) > 60, np.asarray(v) > 40], [3, 2, 1], 0)
need = ~((band(a) == band(b)) & (np.abs(a - b) <= 10))
pd.DataFrame({"sample_id": np.array(both)[need], "A": a[need], "B": b[need],
              "A_used": A.loc[np.array(both)[need], "fvl_ingredients_used"].values,
              "B_used": B.loc[np.array(both)[need], "fvl_ingredients_used"].values}).to_csv(
    f"{D}/needs_adjudication.tsv", sep="\t", index=False)
ref = pd.Series((a + b) / 2, index=both)
adj_n = 0
if os.path.exists(f"{D}/adjudication.tsv"):
    J = pd.read_csv(f"{D}/adjudication.tsv", sep="\t", dtype=str).fillna("").set_index("sample_id")
    J["v"] = pd.to_numeric(J.adjudicated_fvl, errors="coerce")
    for i in np.array(both)[need]:
        assert i in J.index and pd.notna(J.loc[i, "v"]), f"not adjudicated: {i}"
        ref[i] = J.loc[i, "v"]; adj_n += 1
else:
    assert not need.any(), f"{need.sum()} products need adjudication (needs_adjudication.tsv)"


def icc21(x, y):
    m = np.c_[x, y]; n, k = m.shape; gm = m.mean()
    msr = k * ((m.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((m.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


df = pd.read_parquet("data/declared_dataset.parquet").drop_duplicates("code").set_index("code")


def grade(code, fvl):
    r = df.loc[code]; fl = flags_from_categories(r.categories_tags, r.sweet)
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat, salt=r.salt,
                   fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"], fl["is_water"],
                              fl["is_fat_oil_nuts_seeds"])


V = K.loc[both].copy()
V["ref"] = ref
V["d"] = V.fvl_declared - V.ref
V["g_ent"] = [grade(c, v) for c, v in zip(V.code, V.fvl_declared)]
V["g_ref"] = [grade(c, v) for c, v in zip(V.code, V.ref)]
V["g0"] = [grade(c, 0) for c in V.code]
V["g100"] = [grade(c, 100) for c in V.code]
V["dep"] = V.g0 != V.g100
V["g_op"] = [grade(c, v) if pd.notna(v) else None for c, v in zip(V.code, V.fvl_operator_estimate)]


def comp(sub, col):
    s = sub[sub[col].notna()]
    d = s[col] - s.ref
    gcol = "g_ent" if col == "fvl_declared" else "g_op"
    gd = (s[gcol] != s.g_ref)
    k = int(gd.sum()); n = len(s)
    out = {"n": n, "mean_abs_diff": float(d.abs().mean()), "median_abs_diff": float(d.abs().median()),
           "mean_diff": float(d.mean()), "pearson_r": float(pearsonr(s[col], s.ref)[0]) if n > 2 else None,
           "within_10_pct": float(100 * (d.abs() <= 10).mean()), "diff_25_or_more_pct": float(100 * (d.abs() >= 25).mean()),
           "same_band_pct": float(100 * (band(s[col]) == band(s.ref)).mean()),
           "grade_differs": k, "grade_differs_pct": float(100 * k / n), "grade_differs_wilson": [100 * x for x in wilson(k, n)]}
    if col == "fvl_declared":
        gi = lambda g: GR.index(g)
        out["grade_entered_more_favorable"] = int(sum(gi(x) < gi(y) for x, y in zip(s.g_ent, s.g_ref)))
        out["grade_entered_less_favorable"] = int(sum(gi(x) > gi(y) for x, y in zip(s.g_ent, s.g_ref)))
    return out


OUT = {"n_drawn": int(len(K)), "n_both_verifiable": len(both),
       "not_verifiable": {"A": int((A.verifiable == "N").sum()), "B": int((B.verifiable == "N").sum())},
       "agreement": {"icc_2_1": icc21(a, b), "band_agreement": float((band(a) == band(b)).mean()),
                     "within_10": float((np.abs(a - b) <= 10).mean()), "adjudicated_n": adj_n},
       "entry_pattern_sample": {"zero_pct": float(100 * (V.fvl_declared == 0).mean()),
                                "multiple_of_10_pct": float(100 * (V.fvl_declared % 10 == 0).mean())},
       "entered_vs_reference": {"all": comp(V, "fvl_declared"), "fvl_dependent": comp(V[V.dep], "fvl_declared")},
       "operator_vs_reference": {"all": comp(V, "fvl_operator_estimate"),
                                 "fvl_dependent": comp(V[V.dep], "fvl_operator_estimate")},
       "differences": [float(x) for x in V.d]}
json.dump(OUT, open("data/entered_value_check.json", "w", encoding="utf-8"), indent=1)
e, o = OUT["entered_vs_reference"]["all"], OUT["operator_vs_reference"]["all"]
print(f"verifiable {len(both)}; ICC {OUT['agreement']['icc_2_1']:.3f}; adjudicated {adj_n}")
print(f"entered vs ref: MAE {e['mean_abs_diff']:.1f}, r {e['pearson_r']:.2f}, within10 {e['within_10_pct']:.1f}%, "
      f"band {e['same_band_pct']:.1f}%, grade differs {e['grade_differs']} ({e['grade_differs_pct']:.1f}%)")
print(f"operator vs ref: MAE {o['mean_abs_diff']:.1f}, r {o['pearson_r']:.2f}, grade differs {o['grade_differs_pct']:.1f}%")
print("dependent:", OUT["entered_vs_reference"]["fvl_dependent"]["n"], OUT["entered_vs_reference"]["fvl_dependent"]["grade_differs_pct"])
print("[written] data/entered_value_check.json")
