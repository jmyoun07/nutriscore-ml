#!/usr/bin/env python3
"""
Performance in the population the method is meant for (Reviewer 2, comment 9).

The modeling sample (12,565 products with a declared FVL value) differs from the target
population (eligible products of the same snapshot with NO declared FVL value) in market,
category, and grade. Two analyses address the difference.

  1. Stratified results. Grade accuracy of the two-stage model, with product-level
     bootstrap 95% confidence intervals, by food group, by market, and by reference
     grade, for all products, for the FVL-dependent products (grade at FVL 0 differs from
     grade at FVL 100), and for the zero-sensitive subgroup. Zero substitution and the
     operator's ingredient-based estimate are reported alongside.

  2. Inverse-probability weighting. A logistic propensity model of membership in the
     modeling sample versus the target population, on market, food group, published
     grade, NOVA group, and ingredient-text language, gives each modeling-sample product
     the weight (1 - p) / p, so that the weighted sample reproduces the target population
     on those covariates. Weights are truncated at the 99th percentile and normalized.
     Covariate balance (population stability index and standardized differences) is
     reported before and after weighting, with the effective sample size.

Predictions are the product-level cross-validated predictions already stored in
data/paired_predictions.parquet (every product predicted once, out of fold, by the
reported configuration), so that every product of the sample is evaluated; the reported
held-out partition is evaluated as well. The weighting corrects only for the covariates
modeled: it assumes that, given those covariates, the relation between the inputs and the
FVL value is the same in products that declare FVL and products that do not, which the
verified sample of FVL-absent products (verification_sample.py) is designed to test.

Run: python scripts/ipw_stratified.py
Writes data/ipw_stratified.json
"""
import sys, json, math
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

RNG, B = 42, 2000
rng = np.random.default_rng(RNG)
OUT = {"bootstrap": B, "seed": RNG}

P = pd.read_parquet("data/paired_predictions.parquet")
T = pd.read_parquet("data/target_population.parquet",
                    columns=["code", "provenance", "country1", "lang", "food_group1", "nova_group", "grade_off"])
dec = T[T.provenance == "declared"].drop_duplicates("code").set_index("code")
assert P.code.isin(dec.index).all()
S = dec.loc[P.code].reset_index()                      # covariates of the modeling sample, in P order
TG = T[T.provenance != "declared"].drop_duplicates("code").reset_index(drop=True)
OUT["n_sample"], OUT["n_target"] = len(P), len(TG)
OUT["target_by_provenance"] = TG.provenance.value_counts().to_dict()
print(f"modeling sample {len(P):,}; target population {len(TG):,} {OUT['target_by_provenance']}")

# ---- covariates ---------------------------------------------------------------------------
TOPC = ["en:france", "en:spain", "en:belgium", "en:germany", "en:italy", "en:united-states",
        "en:united-kingdom", "en:switzerland", "en:netherlands", "en:canada", "en:austria", "en:portugal"]
CNAME = {"en:france": "France", "en:spain": "Spain", "en:belgium": "Belgium", "en:germany": "Germany",
         "en:italy": "Italy", "en:united-states": "United States", "en:united-kingdom": "United Kingdom",
         "en:switzerland": "Switzerland", "en:netherlands": "Netherlands", "en:canada": "Canada",
         "en:austria": "Austria", "en:portugal": "Portugal", "other": "Other markets"}
FG = {"en:sugary-snacks": "Sugary snacks", "en:fruits-and-vegetables": "Fruits and vegetables",
      "en:beverages": "Beverages", "en:composite-foods": "Composite foods",
      "en:cereals-and-potatoes": "Cereals and potatoes", "en:fish-meat-eggs": "Fish, meat, and eggs",
      "en:milk-and-dairy-products": "Milk and dairy products", "en:salty-snacks": "Salty snacks",
      "en:fats-and-sauces": "Fats and sauces", "": "No food group", "en:alcoholic-beverages": "No food group"}
LANGS = ["fr", "es", "en", "de", "it", "pt", "nl"]


def cov(df):
    return pd.DataFrame({
        "market": np.where(df.country1.isin(TOPC), df.country1, "other"),
        "food_group": df.food_group1.map(lambda x: FG.get(x, "No food group")),
        "grade": df.grade_off.str.upper(),
        "nova": df.nova_group.fillna(0).astype(int).astype(str).replace({"0": "missing"}),
        "lang": np.where(df.lang.isin(LANGS), df.lang, "other"),
    })


CS, CT = cov(S), cov(TG)
COVS = list(CS.columns)

# ---- outcomes -----------------------------------------------------------------------------
ref = P.reference_grade.values
dep = (P.grade_at_fvl_0 != P.grade_at_fvl_100).values
s1 = (P.stratum == "FVL-sensitive").values
ARMS = {"Two-stage model": P.grade_from_model_cv.values,
        "Zero substitution": P.grade_at_fvl_0.values,
        "Operator estimate": P.grade_from_operator_estimate.values}
CORR = {k: (v == ref).astype(float) for k, v in ARMS.items()}
held = P.in_reported_test_set.values
CORR_HELD = (P.grade_from_model_heldout.values == ref).astype(float)


def boot_ci(x, w=None):
    """Point estimate and product-level bootstrap 95% CI of a (weighted) mean."""
    n = len(x)
    if n == 0:
        return None
    w = np.ones(n) if w is None else w
    est = float(np.sum(w * x) / np.sum(w))
    idx = rng.integers(0, n, size=(B, n))
    bs = np.sum(w[idx] * x[idx], axis=1) / np.sum(w[idx], axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"n": int(n), "acc": est, "lo": float(lo), "hi": float(hi)}


# ---- 1. stratified results ----------------------------------------------------------------
SUBS = {"all": np.ones(len(P), bool), "fvl_dependent": dep, "zero_sensitive": s1}
STRAT = {"food_group": CS.food_group.values,
         "market": np.array([CNAME[m] for m in CS.market]),
         "reference_grade": ref}
OUT["stratified"] = {}
for sname, lab in STRAT.items():
    OUT["stratified"][sname] = {}
    for lv in sorted(set(lab)):
        m = lab == lv
        row = {}
        for sub, sm in SUBS.items():
            mm = m & sm
            row[sub] = {arm: boot_ci(c[mm]) for arm, c in CORR.items()}
            row[sub]["Two-stage model, held-out partition"] = boot_ci(CORR_HELD[mm & held])
        OUT["stratified"][sname][str(lv)] = row
    print(f"\n=== by {sname} (two-stage model, CV) ===")
    for lv, row in OUT["stratified"][sname].items():
        a, dd, z = row["all"]["Two-stage model"], row["fvl_dependent"]["Two-stage model"], \
            row["zero_sensitive"]["Two-stage model"]
        f = lambda r: "   -" if r is None else f"{r['acc']:.3f} ({r['lo']:.3f}-{r['hi']:.3f}) n={r['n']}"
        print(f"  {lv:26} all {f(a)} | dependent {f(dd)} | zero-sensitive {f(z)}")

# ---- 2. inverse-probability weighting -----------------------------------------------------
from sklearn.metrics import roc_auc_score
N_SUPPORT = 50          # a market is supported when the modeling sample holds at least this many products
msize = S.country1.value_counts()
SUPPORTED = sorted(msize[msize >= N_SUPPORT].index)


def psi(a, b):
    keys = set(a) | set(b)
    return float(sum((max(a.get(k, 0), 1e-6) - max(b.get(k, 0), 1e-6)) *
                     math.log(max(a.get(k, 0), 1e-6) / max(b.get(k, 0), 1e-6)) for k in keys))


def dist(v, wt=None):
    wt = np.ones(len(v)) if wt is None else wt
    s_ = pd.Series(wt).groupby(np.asarray(v)).sum()
    return (s_ / s_.sum()).to_dict()


def ipw(name, smask, tmask):
    cs, ct = CS[smask].reset_index(drop=True), CT[tmask].reset_index(drop=True)
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    X = enc.fit_transform(pd.concat([cs, ct], ignore_index=True))
    yv = np.r_[np.ones(len(cs)), np.zeros(len(ct))]
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(X, yv)
    p = lr.predict_proba(X[:len(cs)])[:, 1]
    w_raw = (1 - p) / p
    cap = np.percentile(w_raw, 99)
    w = np.minimum(w_raw, cap); w = w / w.mean()
    R = {"n_sample": int(len(cs)), "n_target": int(len(ct)), "target_share_of_full_target": float(tmask.mean()),
         "truncation_percentile": 99, "truncated_n": int((w_raw > cap).sum()),
         "effective_sample_size": float(w.sum() ** 2 / (w ** 2).sum()),
         "weight_max_over_mean": float(w.max()),
         "auc_membership": float(roc_auc_score(yv, lr.predict_proba(X)[:, 1]))}
    print(f"\n=== IPW, target: {name} ===")
    print(f"  sample {len(cs):,}; target {len(ct):,} ({100 * tmask.mean():.1f}% of the full target); "
          f"AUC {R['auc_membership']:.3f}; ESS {R['effective_sample_size']:,.0f}; {R['truncated_n']} truncated")
    bal = {}
    for cname in COVS:
        dt, du, dw = dist(ct[cname].values), dist(cs[cname].values), dist(cs[cname].values, w)
        smd = {}
        for k in dt:
            pt, pu, pw = dt[k], du.get(k, 0), dw.get(k, 0)
            sd = math.sqrt((pt * (1 - pt) + pu * (1 - pu)) / 2) or 1
            smd[k] = {"target": pt, "unweighted": pu, "weighted": pw,
                      "smd_unweighted": (pu - pt) / sd, "smd_weighted": (pw - pt) / sd}
        bal[cname] = {"psi_unweighted": psi(du, dt), "psi_weighted": psi(dw, dt),
                      "max_abs_smd_unweighted": max(abs(v["smd_unweighted"]) for v in smd.values()),
                      "max_abs_smd_weighted": max(abs(v["smd_weighted"]) for v in smd.values()),
                      "levels": smd}
        print(f"  {cname:10} PSI {bal[cname]['psi_unweighted']:.3f} -> {bal[cname]['psi_weighted']:.3f}; "
              f"max |SMD| {bal[cname]['max_abs_smd_unweighted']:.2f} -> {bal[cname]['max_abs_smd_weighted']:.2f}")
    R["balance"] = bal
    R["unweighted"], R["weighted"], R["weighted_paired_difference"] = {}, {}, {}
    for sub, sm in SUBS.items():
        sm = sm[smask]
        R["unweighted"][sub] = {arm: boot_ci(c[smask][sm]) for arm, c in CORR.items()}
        R["weighted"][sub] = {arm: boot_ci(c[smask][sm], w[sm]) for arm, c in CORR.items()}
        R["weighted_paired_difference"][sub] = boot_ci(
            (CORR["Two-stage model"] - CORR["Zero substitution"])[smask][sm], w[sm])
        for arm in ARMS:
            u, v = R["unweighted"][sub][arm], R["weighted"][sub][arm]
            print(f"  {sub:15} {arm:18} {u['acc']:.3f} ({u['lo']:.3f}-{u['hi']:.3f}) -> "
                  f"{v['acc']:.3f} ({v['lo']:.3f}-{v['hi']:.3f})")
    R["weighted_share"] = {"fvl_dependent": float(np.sum(w * dep[smask]) / w.sum()),
                           "zero_sensitive": float(np.sum(w * s1[smask]) / w.sum()),
                           "unweighted_fvl_dependent": float(dep[smask].mean()),
                           "unweighted_zero_sensitive": float(s1[smask].mean())}
    print("  shares:", {k: round(v, 3) for k, v in R["weighted_share"].items()})
    return R


OUT["ipw"] = {"covariates": COVS, "support_threshold": N_SUPPORT,
              "supported_markets": SUPPORTED,
              "target_share_by_market": (TG.country1.value_counts(normalize=True).head(15)).to_dict(),
              "sample_n_by_market": msize.head(15).to_dict()}
OUT["ipw"]["full_target"] = ipw("full target population", np.ones(len(CS), bool), np.ones(len(CT), bool))
OUT["ipw"]["supported_target"] = ipw("markets with sample support", S.country1.isin(SUPPORTED).values,
                                     TG.country1.isin(SUPPORTED).values)

# ---- Bulgaria, a supported market, reported as its own stratum (added after review) ------------
# Reporting only: the weighting covariate above is unchanged, and a separate random stream keeps every
# earlier interval as it was. "Other markets" is restated without Bulgaria.
rng = np.random.default_rng(RNG + 1)
_mk = np.array([CNAME[m] for m in CS.market])
_bg = (S.country1.values == "en:bulgaria")
assert not (_bg & (_mk != "Other markets")).any()
for lv, m in (("Bulgaria", _bg), ("Other markets", (_mk == "Other markets") & ~_bg)):
    row = {}
    for sub, sm in SUBS.items():
        mm = m & sm
        row[sub] = {arm: boot_ci(c[mm]) for arm, c in CORR.items()}
        row[sub]["Two-stage model, held-out partition"] = boot_ci(CORR_HELD[mm & held])
    OUT["stratified"]["market"][lv] = row
OUT["stratified"]["market"] = dict(sorted(OUT["stratified"]["market"].items()))
print("Bulgaria:", OUT["stratified"]["market"]["Bulgaria"]["all"]["Two-stage model"])

json.dump(OUT, open("data/ipw_stratified.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("[written] data/ipw_stratified.json")
