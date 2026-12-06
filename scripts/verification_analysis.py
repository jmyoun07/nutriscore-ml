#!/usr/bin/env python3
"""
Analysis of the independently verified sample of FVL-absent products (Reviewer 2,
comment 9), run once the two rater sheets and the adjudication sheet are complete.

Reference value. Each product's FVL value was recorded independently by two raters under
the 2023 definition (Verification_protocol.docx). Where the two values fall in the same
FVL point band (<=40, >40-60, >60-80, >80; points are awarded only above a threshold) and
differ by no more than 10 percentage points, the reference is their mean; otherwise the
adjudicated value is used, and its absence is an error. The reference grade is the grade
the version-pinned scorer returns from the recorded nutrient panel and the reference FVL.

Reported:
  inter-rater agreement   ICC(2,1) (absolute agreement) of the FVL values, agreement on
                          the FVL point band and on the resulting grade, quadratic-weighted
                          kappa of the bands
  accuracy                grade accuracy of the two-stage model, zero substitution, and the
                          operator's ingredient-based estimate where one exists, with Wilson
                          95% intervals (unweighted) and stratified bootstrap 95% intervals
                          (weighted to the FVL-dependent products of the target population)
  by market support       the markets the weighting analysis represents, and the others
  FVL error               mean absolute error of the predicted FVL value
  population accuracy     combining the weighted FVL-dependent accuracy with the share of
                          FVL-invariant products, whose grade is correct by construction

Run: python scripts/verification_analysis.py [SHEET_DIR RATER1 RATER2 ADJUDICATION OUT_JSON]
     (defaults: ../Verification_sample, the two author sheets, data/verification_results.json)
Writes data/verification_results.json (or OUT_JSON)
"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from nutriscore_2023 import NutriInput, flags_from_categories, compute_score_2023, compute_grade_2023

A_ = sys.argv[1:] if len(sys.argv) > 1 else ["../Verification_sample", "Verification_rater1.xlsx",
                                              "Verification_rater2.xlsx", "Verification_adjudication.xlsx",
                                              "data/verification_results.json"]
D, F1, F2, FA, OUT_JSON = A_
FV = "FVL %, 2023 definition (0-100)"
OK = "Verifiable (Y/N)"
B, RNG = 2000, 42
rng = np.random.default_rng(RNG)
OUT = {}

key = pd.read_parquet("data/verification_key.parquet").set_index("sample_id")
meta = json.load(open("data/verification_sample.json", encoding="utf-8"))


def read(name):
    x = pd.read_excel(f"{D}/{name}", sheet_name="Verification", dtype={"GTIN": str}).set_index("Sample ID")
    assert set(x.index) == set(key.index), f"{name}: sample IDs altered"
    assert (x.loc[key.index, "GTIN"].astype(str).values == key.code.values).all(), f"{name}: rows reordered"
    return x


r1, r2 = read(F1), read(F2)
adj = read(FA)


def band(v):
    return np.select([v > 80, v > 60, v > 40], [3, 2, 1], 0)


# ---- verified set and replacements -------------------------------------------------------
y1 = r1[OK].astype(str).str.upper().str.strip().eq("Y")
y2 = r2[OK].astype(str).str.upper().str.strip().eq("Y")
filled = r1[OK].notna() | r2[OK].notna()
both = y1 & y2 & r1[FV].notna() & r2[FV].notna()
key["verified"] = both.reindex(key.index)
key["attempted"] = filled.reindex(key.index)
OUT["replacements"] = {}
for g, k in key.groupby("replacement_group"):
    main = k[k.role == "main"]
    res = k[k.role != "main"].copy()
    res["no"] = res.role.str.extract(r"(\d+)$")[0].astype(int)
    n_fail = int((~main.verified).sum())
    used = res.sort_values("no").head(n_fail)
    assert not res[~res.index.isin(used.index)].attempted.any(), \
        f"group {g}: a reserve beyond the {n_fail} needed was used"
    OUT["replacements"][g] = {"main_not_verifiable": n_fail, "reserves_used": int(len(used)),
                              "reserves_verified": int(used.verified.sum())}
v = key[key.verified].copy()
assert len(v) > 0, "no product verified yet"
OUT["n_verified"] = int(len(v))
OUT["n_attempted"] = int(key.attempted.sum())
OUT["not_verifiable_reasons"] = r1.loc[~y1 & filled, "If N: reason"].fillna("").value_counts().to_dict()
print(f"verified {len(v)} of {key.attempted.sum()} attempted; replacements {OUT['replacements']}")

# ---- inter-rater agreement and reference value -------------------------------------------
a, b = r1.loc[v.index, FV].astype(float).values, r2.loc[v.index, FV].astype(float).values
assert ((a >= 0) & (a <= 100) & (b >= 0) & (b <= 100)).all()
k_, n_ = 2, len(a)
Y = np.c_[a, b]
gm = Y.mean()
msr = k_ * ((Y.mean(1) - gm) ** 2).sum() / (n_ - 1)
msc = n_ * ((Y.mean(0) - gm) ** 2).sum() / (k_ - 1)
sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
mse = sse / ((n_ - 1) * (k_ - 1))
icc = (msr - mse) / (msr + (k_ - 1) * mse + k_ * (msc - mse) / n_)
same_band = band(a) == band(b)
close = np.abs(a - b) <= 10
need_adj = ~(same_band & close)
adjv = adj.loc[v.index, "Adjudicated FVL %"].astype(float).values
missing = need_adj & np.isnan(adjv)
assert not missing.any(), f"adjudication missing for {list(v.index[missing])}"
v["ref_fvl"] = np.where(need_adj, adjv, (a + b) / 2)
OUT["agreement"] = {"icc_2_1": float(icc), "band_agreement": float(same_band.mean()),
                    "within_10_points": float(close.mean()),
                    "band_kappa_quadratic": float(cohen_kappa_score(band(a), band(b), weights="quadratic")),
                    "adjudicated_n": int(need_adj.sum()),
                    "mean_abs_difference": float(np.abs(a - b).mean())}


def grade(r, fvl):
    fl = flags_from_categories(r.categories_tags, r.sweet)
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat, salt=r.salt,
                   fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"], fl["is_water"],
                              fl["is_fat_oil_nuts_seeds"])


v["ref_grade"] = [grade(r, f) for _, r in v.iterrows() for f in [r.ref_fvl]]
g1 = np.array([grade(r, f) for (_, r), f in zip(v.iterrows(), a)])
g2 = np.array([grade(r, f) for (_, r), f in zip(v.iterrows(), b)])
OUT["agreement"]["grade_agreement"] = float((g1 == g2).mean())
v["zero_sensitive"] = v.ref_grade != v.grade_at_fvl_0
v["op_grade"] = [grade(r, r.fvl_operator_value) if pd.notna(r.fvl_operator_value) else None
                 for _, r in v.iterrows()]
print("agreement:", {k: round(x, 3) if isinstance(x, float) else x for k, x in OUT["agreement"].items()})

# ---- accuracy ----------------------------------------------------------------------------
n_h = v.groupby("stratum").size()
v["w"] = v.stratum_pool_n / v.stratum.map(n_h)


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return float(c - h), float(c + h)


def wboot(x, w, strata):
    est = float(np.sum(w * x) / np.sum(w))
    bs = []
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    for _ in range(B):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        bs.append(np.sum(w[idx] * x[idx]) / np.sum(w[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"est": est, "lo": float(lo), "hi": float(hi)}


rng_q = np.random.default_rng(RNG + 1)   # separate stream: leaves the accuracy intervals above unchanged
G5 = {g: i for i, g in enumerate("abcde")}


def wqwk(a, b, w, k=5):
    """Quadratic weighted kappa with case weights (weighted confusion matrix)."""
    O = np.zeros((k, k)); np.add.at(O, (a, b), w)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = np.subtract.outer(np.arange(k), np.arange(k)) ** 2.0
    return float(1 - (W * O).sum() / (W * E).sum())


def qwk_boot(sub, cols):
    """Weighted QWK of each column against the reference, and model minus operator, with a stratified
    bootstrap (Reviewer 2, comment 13)."""
    ref_ = sub.ref_grade.str.lower().map(G5).values; w = sub.w.values; st = sub.stratum.values
    P = {c: sub[c].str.lower().map(G5).values for c in cols}
    est = {c: wqwk(ref_, P[c], w) for c in cols}
    groups = [np.where(st == s)[0] for s in np.unique(st)]
    bs = {c: [] for c in cols}
    for _ in range(B):
        idx = np.concatenate([g[rng_q.integers(0, len(g), len(g))] for g in groups])
        for c in cols:
            bs[c].append(wqwk(ref_[idx], P[c][idx], w[idx]))
    out = {c: {"est": est[c], "lo": float(np.percentile(bs[c], 2.5)), "hi": float(np.percentile(bs[c], 97.5))}
           for c in cols}
    d = np.array(bs["grade_from_model"]) - np.array(bs["op_grade"])
    out["model minus operator"] = {"est": est["grade_from_model"] - est["op_grade"],
                                   "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    return out


def summarize(m):
    sub = v[m]
    R = {"n": int(len(sub))}
    if len(sub) == 0:
        return R
    for arm, col in (("Two-stage model", "grade_from_model"), ("Zero substitution", "grade_at_fvl_0"),
                     ("Operator estimate", "op_grade")):
        ok = sub[col].notna() if arm == "Operator estimate" else np.ones(len(sub), bool)
        s2 = sub[ok]
        c = (s2[col] == s2.ref_grade).values.astype(float)
        R[arm] = {"n": int(len(s2)), "acc": float(c.mean()) if len(s2) else None,
                  "wilson": wilson(int(c.sum()), len(s2)),
                  "weighted": wboot(c, s2.w.values, s2.stratum.values) if len(s2) else None}
    cm = (sub.grade_from_model == sub.ref_grade).values.astype(float)
    for arm, col in (("Zero substitution", "grade_at_fvl_0"), ("Operator estimate", "op_grade")):
        R[f"Two-stage model minus {arm}"] = wboot(cm - (sub[col] == sub.ref_grade).values.astype(float),
                                                  sub.w.values, sub.stratum.values)
    R["fvl_mae"] = float(np.abs(sub.model_fvl - sub.ref_fvl).mean())
    R["fvl_mae_operator"] = float(np.abs(sub.fvl_operator_value.clip(0, 100).fillna(0) - sub.ref_fvl).mean())
    R["operator_estimate_available"] = int(sub.fvl_operator_value.notna().sum())
    if sub.op_grade.notna().all() and len(sub) >= 20:
        R["qwk_weighted"] = qwk_boot(sub, ["grade_from_model", "grade_at_fvl_0", "op_grade"])
    R["zero_sensitive_share_weighted"] = float(np.sum(sub.w * sub.zero_sensitive) / sub.w.sum())
    return R


OUT["fvl_dependent"] = summarize(np.ones(len(v), bool))
OUT["zero_sensitive"] = summarize(v.zero_sensitive.values)
OUT["supported_market"] = summarize(v.supported_market.values)
OUT["unsupported_market"] = summarize(~v.supported_market.values)
dep_share = meta["pool_fvl_dependent_share"]
wd = OUT["fvl_dependent"]["Two-stage model"]["weighted"]
OUT["population_accuracy"] = {k: (1 - dep_share) + dep_share * wd[k] for k in ("est", "lo", "hi")}
OUT["population_accuracy"]["fvl_dependent_share"] = dep_share
for arm, col in (("Zero substitution", "grade_at_fvl_0"), ("Operator estimate", "op_grade")):
    wa = wboot((v[col] == v.ref_grade).values.astype(float), v.w.values, v.stratum.values)
    OUT["population_accuracy"][arm] = {k: (1 - dep_share) + dep_share * wa[k] for k in ("est", "lo", "hi")}
OUT["reference_band"] = {str(k): int(x) for k, x in pd.Series(band(v.ref_fvl.values)).value_counts().sort_index().items()}
OUT["reference_zero_n"] = int((v.ref_fvl == 0).sum())
for nm in ("fvl_dependent", "zero_sensitive", "supported_market", "unsupported_market"):
    R = OUT[nm]
    if R["n"] == 0:
        continue
    print(f"\n{nm} (n={R['n']}; FVL MAE {R['fvl_mae']:.1f}, operator {R['fvl_mae_operator']:.1f}; "
          f"operator estimate stored for {R['operator_estimate_available']})")
    for k in ("Zero substitution", "Operator estimate"):
        d_ = R[f"Two-stage model minus {k}"]
        print(f"  model minus {k}: {d_['est']:+.3f} ({d_['lo']:+.3f} to {d_['hi']:+.3f}) weighted")
    for arm in ("Two-stage model", "Zero substitution", "Operator estimate"):
        x = R[arm]
        if x["n"]:
            print(f"  {arm:18} {x['acc']:.3f} (Wilson {x['wilson'][0]:.3f}-{x['wilson'][1]:.3f}); weighted "
                  f"{x['weighted']['est']:.3f} ({x['weighted']['lo']:.3f}-{x['weighted']['hi']:.3f}) n={x['n']}")
print(f"\npopulation accuracy (FVL-invariant share {1 - dep_share:.3f} correct by construction): "
      f"{OUT['population_accuracy']['est']:.3f} ({OUT['population_accuracy']['lo']:.3f}-"
      f"{OUT['population_accuracy']['hi']:.3f})")
json.dump(OUT, open(OUT_JSON, "w", encoding="utf-8"), indent=1)
print("[written]", OUT_JSON)
# per-product reference values and predictions, for the head-to-head comparison with the operator's estimate
# (operator_head_to_head.py; Reviewer 2, comment 13)
v.assign(op_fvl=v.fvl_operator_value)[["code", "stratum", "w", "ref_fvl", "ref_grade", "model_fvl", "grade_from_model",
                                       "op_fvl", "op_grade", "grade_at_fvl_0", "grade_at_fvl_100"]].reset_index().to_parquet(
    os.path.join(os.path.dirname(OUT_JSON), "verification_reference.parquet"), index=False)
