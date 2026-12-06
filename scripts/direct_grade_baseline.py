#!/usr/bin/env python3
"""
Direct grade-prediction baseline (Reviewer 1, major comment 1).

Question: is the intermediate FVL-estimation step necessary? A tree-based learner
can predict the Nutri-Score grade DIRECTLY from nutrients + ingredient text +
category, without FVL as an input feature. This script adds that direct arm on
the SAME training/test partition and the SAME predictors as the two-stage model
reported in Table 3, and compares the two overall and in the FVL-sensitive
subgroup.

Arms
  TS   two-stage: LightGBM regressor -> FVL -> version-pinned official scorer
  D1   direct multiclass LightGBM classifier (A-E)
  D2   direct ordinal LightGBM regressor on the grade index, rounded
  D3   D1 + the six Nutri-Score category flags the scorer itself consumes
  D4   D2 + the same six category flags

Secondary analyses
  (a) algorithmic admissibility: share of predictions that no value of FVL in
      [0,100] could produce under the official algorithm
  (b) product-level bootstrap (2000 resamples) of TS - best-direct differences
  (c) France -> non-France transport
  (d) one additionally missing nutrient (fiber withheld at test time)

Run: PYTHONPATH=scripts python scripts/direct_grade_baseline.py
"""
# The category-mean FVL feature was removed from the estimator: it put each
# training product's own declared value into the mean that product then received,
# and category_feature_audit.py shows the feature contributes nothing once that
# leak is removed. The category mean remains as an imputation BASELINE.
import sys, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

RNG = 42
B = 2000
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
FLAG_KEYS = ["is_beverage", "is_water", "is_cheese", "is_fat_oil_nuts_seeds",
             "is_red_meat_product", "has_non_nutritive_sweetener"]

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
print(f"rows: {n:,}")

flags_list = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]


def grade_of(i, fvl, fiber=None, use_fiber=True):
    r = df.iloc[i]
    fl = flags_list[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat,
                   fat=r.fat, salt=r.salt,
                   fiber=(r.fiber if use_fiber else None),
                   proteins=r.proteins, fvl=float(fvl), **fl)
    s = compute_score_2023(x)
    return compute_grade_2023(s["score"], fl["is_beverage"], fl["is_water"],
                              fl["is_fat_oil_nuts_seeds"])


idx = np.arange(n)
y_fvl = df.fvl_declared.values
true_grade = np.array([grade_of(i, y_fvl[i]) for i in idx])
grade_fvl0 = np.array([grade_of(i, 0.0) for i in idx])
grade_fvl100 = np.array([grade_of(i, 100.0) for i in idx])
sensitive = true_grade != grade_fvl0
print(f"FVL-sensitive: {sensitive.sum():,} ({100*sensitive.mean():.1f}%)")

tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)
y_idx = np.array([G2I[g] for g in true_grade])

# ---------------- shared feature block (identical to the two-stage model) -----
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
tfidf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tfidf.fit(df.ingredients_text.iloc[tr])
Xtxt = tfidf.transform(df.ingredients_text)
cat_mean = df.iloc[tr].groupby("cat_leaf")["fvl_declared"].mean()
global_mean = df.fvl_declared.iloc[tr].mean()
cat_feat = df.cat_leaf.map(cat_mean).fillna(global_mean).values.reshape(-1, 1)
Xflags = np.array([[float(fl[k]) for k in FLAG_KEYS] for fl in flags_list])


def build(rows, num=None, with_flags=False):
    num = Xnum if num is None else num
    blocks = [sp.csr_matrix(num[rows]), Xtxt[rows]]
    if with_flags:
        blocks.append(sp.csr_matrix(Xflags[rows]))
    return sp.hstack(blocks).tocsr()


HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)


def fit_reg(X, y):
    return lgb.LGBMRegressor(**HP).fit(X, y)


def fit_clf(X, y):
    return lgb.LGBMClassifier(objective="multiclass", num_class=5, **HP).fit(X, y)


# ---------------- arms --------------------------------------------------------
def two_stage(num=None, use_fiber=True):
    m = fit_reg(build(tr, num), y_fvl[tr])
    fvl_hat = np.clip(m.predict(build(te, num)), 0, 100)
    g = np.array([grade_of(i, f, use_fiber=use_fiber) for i, f in zip(te, fvl_hat)])
    return g, fvl_hat


def direct_multiclass(num=None, with_flags=False):
    m = fit_clf(build(tr, num, with_flags), y_idx[tr])
    p = m.predict(build(te, num, with_flags))
    return np.array([GR[int(k)] for k in p])


def direct_ordinal(num=None, with_flags=False):
    m = fit_reg(build(tr, num, with_flags), y_idx[tr].astype(float))
    p = np.clip(np.rint(m.predict(build(te, num, with_flags))), 0, 4).astype(int)
    return np.array([GR[k] for k in p])


def report(name, g, fvl_hat=None, rows=None, store=None, band=None):
    rows = te if rows is None else rows
    tg = true_grade[rows]
    gi = np.array([G2I[x] for x in g])
    ti = np.array([G2I[x] for x in tg])
    sm = sensitive[rows]
    acc = (g == tg).mean()
    qwk = cohen_kappa_score(ti, gi, weights="quadratic", labels=list(range(5)))
    gmae = np.abs(gi - ti).mean()
    off1_n = int((np.abs(gi - ti) > 1).sum())
    off1 = off1_n / len(rows)
    accs = (g[sm] == tg[sm]).mean() if sm.sum() else np.nan
    qwks = (cohen_kappa_score(ti[sm], gi[sm], weights="quadratic", labels=list(range(5)))
            if sm.sum() > 1 else np.nan)
    ns = ~sm
    accns = (g[ns] == tg[ns]).mean() if ns.sum() else np.nan
    # admissibility: is the predicted grade reachable for some FVL in [0,100]?
    g0, g100 = (grade_fvl0, grade_fvl100) if band is None else band
    lo = np.array([G2I[x] for x in g100[rows]])   # best attainable grade
    hi = np.array([G2I[x] for x in g0[rows]])     # worst attainable grade
    inadm_n = int(((gi < np.minimum(lo, hi)) | (gi > np.maximum(lo, hi))).sum())
    inadm = inadm_n / len(rows)
    mae = mean_absolute_error(y_fvl[rows], fvl_hat) if fvl_hat is not None else np.nan
    print(f"  {name:38} acc={acc:.4f} QWK={qwk:.4f} accNS={accns:.4f} gMAE={gmae:.3f} "
          f"off>1={100*off1:.2f}%(n={off1_n}) inadm={100*inadm:.2f}%(n={inadm_n}) | "
          f"SENS(n={sm.sum()}): acc={accs:.4f} QWK={qwks:.4f}"
          + (f" | FVL_MAE={mae:.2f}" if fvl_hat is not None else ""))
    d = dict(name=name, n=int(len(rows)), n_sens=int(sm.sum()), n_nonsens=int(ns.sum()),
             acc=acc, qwk=qwk, acc_ns=accns, gmae=gmae, off1=off1, off1_n=off1_n,
             inadm=inadm, inadm_n=inadm_n, acc_s=accs, qwk_s=qwks, fvl_mae=mae,
             gi=gi, ti=ti, sm=sm)
    if store is not None:
        store.append(d)
    return d


print(f"\ntrain n={len(tr):,}  test n={len(te):,}  (sensitive in test: {sensitive[te].sum():,})")
print("\n=== PRIMARY: two-stage vs direct grade prediction (identical split, identical predictors) ===")
res = []
g_ts, fvl_ts = two_stage()
report("TS two-stage (FVL -> official scorer)", g_ts, fvl_ts, store=res)
report("D1 direct multiclass", direct_multiclass(), store=res)
report("D2 direct ordinal (rounded)", direct_ordinal(), store=res)
report("D3 direct multiclass + category flags", direct_multiclass(with_flags=True), store=res)
report("D4 direct ordinal + category flags", direct_ordinal(with_flags=True), store=res)

ts = res[0]
best_d = max(res[1:], key=lambda d: d["acc_s"])
print(f"\n  best direct arm (FVL-sensitive accuracy): {best_d['name']}")
print(f"  TS - best direct : acc {ts['acc_s']:.3f} - {best_d['acc_s']:.3f} = {ts['acc_s']-best_d['acc_s']:+.3f}"
      f" | QWK {ts['qwk_s']:.3f} - {best_d['qwk_s']:.3f} = {ts['qwk_s']-best_d['qwk_s']:+.3f}")

# ---------------- bootstrap ---------------------------------------------------
print(f"\n=== BOOTSTRAP ({B} product-level resamples of the held-out test set) ===")
rng = np.random.RandomState(RNG)
nt = len(te)
keep = np.arange(nt)
acc_rows = {d["name"]: [] for d in res}
qwk_rows = {d["name"]: [] for d in res}
d_acc, d_qwk = [], []


def aq(t, p):
    return (p == t).mean(), cohen_kappa_score(t, p, weights="quadratic", labels=list(range(5)))


for _ in range(B):
    bs = rng.choice(keep, size=nt, replace=True)
    s = bs[res[0]["sm"][bs]]
    if len(s) < 2:
        continue
    vals = {}
    for d in res:
        a, q = aq(d["ti"][s], d["gi"][s])
        acc_rows[d["name"]].append(a)
        qwk_rows[d["name"]].append(q)
        vals[d["name"]] = (a, q)
    d_acc.append(vals[ts["name"]][0] - vals[best_d["name"]][0])
    d_qwk.append(vals[ts["name"]][1] - vals[best_d["name"]][1])


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


print("  FVL-sensitive subgroup, accuracy and QWK with 95% percentile CI:")
for d in res:
    la, ha = ci(acc_rows[d["name"]])
    lq, hq = ci(qwk_rows[d["name"]])
    print(f"    {d['name']:34} acc {d['acc_s']:.3f} [{la:.3f}, {ha:.3f}]   "
          f"QWK {d['qwk_s']:.3f} [{lq:.3f}, {hq:.3f}]")
la, ha = ci(d_acc)
lq, hq = ci(d_qwk)
print(f"\n  TS - {best_d['name']}:")
print(f"    delta accuracy {ts['acc_s']-best_d['acc_s']:+.3f}  95% CI [{la:+.3f}, {ha:+.3f}]")
print(f"    delta QWK      {ts['qwk_s']-best_d['qwk_s']:+.3f}  95% CI [{lq:+.3f}, {hq:+.3f}]")

# ---------------- transport ---------------------------------------------------
print("\n=== TRANSPORT: train on France, test on non-France ===")
is_fr = df.country1.fillna("").str.contains("france").values
tr2 = np.where(is_fr)[0]
te2 = np.where(~is_fr)[0]
print(f"  train (France) n={len(tr2):,}  test (non-France) n={len(te2):,}")

tfidf2 = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tfidf2.fit(df.ingredients_text.iloc[tr2])
Xtxt2 = tfidf2.transform(df.ingredients_text)
cat_mean2 = df.iloc[tr2].groupby("cat_leaf")["fvl_declared"].mean()
gm2 = df.fvl_declared.iloc[tr2].mean()
cat_feat2 = df.cat_leaf.map(cat_mean2).fillna(gm2).values.reshape(-1, 1)


def build2(rows, with_flags=False):
    blocks = [sp.csr_matrix(Xnum[rows]), Xtxt2[rows]]
    if with_flags:
        blocks.append(sp.csr_matrix(Xflags[rows]))
    return sp.hstack(blocks).tocsr()


m_ts2 = fit_reg(build2(tr2), y_fvl[tr2])
fvl2 = np.clip(m_ts2.predict(build2(te2)), 0, 100)
g_ts2 = np.array([grade_of(i, f) for i, f in zip(te2, fvl2)])
res2 = []
report("TS two-stage", g_ts2, fvl2, rows=te2, store=res2)
for nm, fn, wf in [("D1 direct multiclass", fit_clf, False),
                   ("D3 direct multiclass + flags", fit_clf, True)]:
    m = fn(build2(tr2, wf), y_idx[tr2])
    g = np.array([GR[int(k)] for k in m.predict(build2(te2, wf))])
    report(nm, g, rows=te2, store=res2)
for nm, wf in [("D2 direct ordinal", False), ("D4 direct ordinal + flags", True)]:
    m = fit_reg(build2(tr2, wf), y_idx[tr2].astype(float))
    g = np.array([GR[int(k)] for k in np.clip(np.rint(m.predict(build2(te2, wf))), 0, 4).astype(int)])
    report(nm, g, rows=te2, store=res2)
bd2 = max(res2[1:], key=lambda d: d["acc_s"])
print(f"\n  TS - best direct ({bd2['name']}): acc {res2[0]['acc_s']-bd2['acc_s']:+.3f}, "
      f"QWK {res2[0]['qwk_s']-bd2['qwk_s']:+.3f}")

# ---------------- one additionally missing nutrient ---------------------------
print("\n=== SENSITIVITY: fiber additionally withheld at test time ===")
Xnum_nf = Xnum.copy()
Xnum_nf[te, NUM_COLS.index("fiber")] = np.nan
# admissible band recomputed without fiber, so the band matches the inputs actually available
band_nf = (np.array([grade_of(i, 0.0, use_fiber=False) for i in idx]),
           np.array([grade_of(i, 100.0, use_fiber=False) for i in idx]))
g_ts3, fvl3 = two_stage(num=Xnum_nf, use_fiber=False)
res3 = []
report("TS two-stage (no fiber)", g_ts3, fvl3, store=res3, band=band_nf)
report("D1 direct multiclass (no fiber)", direct_multiclass(num=Xnum_nf), store=res3, band=band_nf)
report("D3 direct multiclass + flags (no fiber)", direct_multiclass(num=Xnum_nf, with_flags=True), store=res3, band=band_nf)
report("D4 direct ordinal + flags (no fiber)", direct_ordinal(num=Xnum_nf, with_flags=True), store=res3, band=band_nf)
bd3 = max(res3[1:], key=lambda d: d["acc_s"])
print(f"\n  TS - best direct ({bd3['name']}): acc {res3[0]['acc_s']-bd3['acc_s']:+.3f}, "
      f"QWK {res3[0]['qwk_s']-bd3['qwk_s']:+.3f}")

# ---------------- dump ---------------------------------------------------------
import json
def strip(ds):
    return [{k: (float(v) if isinstance(v, (float, np.floating)) else v)
             for k, v in d.items() if k not in ("gi", "ti", "sm")} for d in ds]
out = dict(
    n_total=int(n), n_train=int(len(tr)), n_test=int(len(te)),
    n_sens_total=int(sensitive.sum()), n_sens_test=int(sensitive[te].sum()),
    primary=strip(res), transport=strip(res2), no_fiber=strip(res3),
    boot=dict(best_direct=best_d["name"],
              d_acc=[float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))],
              d_qwk=[float(np.percentile(d_qwk, 2.5)), float(np.percentile(d_qwk, 97.5))],
              arms={k: dict(acc_ci=[float(np.percentile(acc_rows[k], 2.5)), float(np.percentile(acc_rows[k], 97.5))],
                            qwk_ci=[float(np.nanpercentile(qwk_rows[k], 2.5)), float(np.nanpercentile(qwk_rows[k], 97.5))])
                     for k in acc_rows}),
)
with open("data/direct_grade_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("\n[written] data/direct_grade_results.json")
print("\n[done]")
