#!/usr/bin/env python3
"""
Audit of the category-mean FVL feature (Reviewer 2, comment 2).

The feature is the mean declared FVL value of the product's leaf category,
computed on the training partition only. For a training product that mean
includes the product's own declared value, which is the target. With 3119 leaf
categories and a training partition of about nine thousand products, many
categories hold a single training product, and for those the feature equals the
target exactly. A held-out or deployment product never contributes to the mean,
so the feature carries information in training that it cannot carry at
deployment.

This script measures that asymmetry and compares four constructions of the
feature on the same partition, seed and pipeline:

  A0  as published: category mean over the training partition, including each
      training product's own value
  A1  leave-one-out: each training product's own value is removed from its
      category mean; categories with a single training product fall back to the
      training global mean
  A2  leave-one-out with shrinkage toward the training global mean, weight m,
      so that a category with few products is pulled toward the global value
  A3  the category feature removed altogether

Test rows are identical in A0 and A1, because a held-out product never entered
the mean; only the training rows differ.

Run: python category_feature_audit.py ; writes data/category_feature_audit.json
"""
import sys, os, json, warnings
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

warnings.filterwarnings("ignore")
RNG, B, SHRINK = 42, 2000, 10.0
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
flags_list = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]
y = df.fvl_declared.values
idx = np.arange(n)


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags_list[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])


true_grade = np.array([grade_of(i, y[i]) for i in idx])
g0 = np.array([grade_of(i, 0.0) for i in idx])
g100 = np.array([grade_of(i, 100.0) for i in idx])
S1 = true_grade != g0                 # FVL-sensitive
DEP = g0 != g100                      # FVL-dependent
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)

OUT = {"shrinkage_weight": SHRINK, "bootstrap_resamples": B}

# ---------------------------------------------------------------- part 1 ----
# The published feature maps the raw leaf category and leaves products without
# one to the training global mean; grouping those products together would give
# them a mean of their own, so the missing value is preserved here.
leaf_s = df["cat_leaf"]
leaf = leaf_s.values
has_cat = leaf_s.notna().values
gm = float(y[tr].mean())
tr_counts = leaf_s.iloc[tr].value_counts()          # products without a category are dropped
sums = df.iloc[tr].groupby("cat_leaf")["fvl_declared"].sum()

n_cat_tr = int(tr_counts.size)
size_of_tr_row = tr_counts.reindex(leaf[tr]).values.astype(float)   # NaN where no category
no_cat_tr = int((~has_cat[tr]).sum())
singleton_rows = int((size_of_tr_row == 1).sum())
self_weight = 1.0 / size_of_tr_row[has_cat[tr]]

bands = {"1": (1, 1), "2": (2, 2), "3 to 5": (3, 5), "6 to 20": (6, 20),
         "more than 20": (21, 10 ** 9)}
cat_size_bands = {k: int(((tr_counts >= a) & (tr_counts <= b)).sum()) for k, (a, b) in bands.items()}
_sz = np.nan_to_num(size_of_tr_row, nan=0.0)
row_size_bands = {k: int(((_sz >= a) & (_sz <= b)).sum()) for k, (a, b) in bands.items()}

seen = set(tr_counts.index)
no_cat_te = int((~has_cat[te]).sum())
te_unseen = int(sum(1 for c, h in zip(leaf[te], has_cat[te]) if h and c not in seen))
te_size = np.array([tr_counts.get(c, 0) if h else 0
                    for c, h in zip(leaf[te], has_cat[te])], dtype=float)
te_singleton = int((te_size == 1).sum())

print(f"modeling sample {n:,}; training {len(tr):,}; held-out {len(te):,}")
print(f"distinct leaf categories in training: {n_cat_tr:,}")
print(f"training products that are the only member of the leaf category: {singleton_rows:,} "
      f"({100*singleton_rows/len(tr):.1f}%)")
print(f"mean weight of a training product's own value in its category mean: "
      f"{self_weight.mean():.3f} (median {np.median(self_weight):.3f})")
print("leaf categories by number of training products: " +
      ", ".join(f"{k}: {v:,}" for k, v in cat_size_bands.items()))
print("training products by size of their leaf category: " +
      ", ".join(f"{k}: {v:,}" for k, v in row_size_bands.items()))
print(f"training products with no leaf category at all: {no_cat_tr:,}")
print(f"held-out products in a leaf category absent from training: {te_unseen:,} "
      f"({100*te_unseen/len(te):.1f}%); held-out products with no leaf category: "
      f"{no_cat_te:,}. Both fall back to the training global mean {gm:.1f}")
print(f"held-out products in a leaf category with a single training product: {te_singleton:,} "
      f"({100*te_singleton/len(te):.1f}%)")

OUT["diagnostics"] = dict(
    n_leaf_categories_training=n_cat_tr, train_n=int(len(tr)), test_n=int(len(te)),
    singleton_training_rows=singleton_rows,
    singleton_training_pct=100 * singleton_rows / len(tr),
    mean_self_weight=float(self_weight.mean()),
    median_self_weight=float(np.median(self_weight)),
    categories_by_size=cat_size_bands, training_rows_by_category_size=row_size_bands,
    test_unseen_category=te_unseen, test_unseen_pct=100 * te_unseen / len(te),
    test_singleton_category=te_singleton, test_singleton_pct=100 * te_singleton / len(te),
    training_rows_without_category=no_cat_tr, test_rows_without_category=no_cat_te,
    test_global_mean_fallback=te_unseen + no_cat_te,
    test_global_mean_fallback_pct=100 * (te_unseen + no_cat_te) / len(te),
    training_global_mean=gm)


# ---------------------------------------------------------- feature builds --
def feat_A0():
    m = sums / tr_counts
    f = pd.Series(leaf).map(m).fillna(gm).values.astype(float)
    return f


def feat_A1():
    f = feat_A0().copy()
    s = sums.reindex(leaf[tr]).values.astype(float)
    c = size_of_tr_row
    with np.errstate(invalid="ignore", divide="ignore"):
        loo = (s - y[tr]) / (c - 1)
    loo = np.where(c > 1, loo, gm)
    f[tr] = loo
    return f


def feat_A2():
    # a product with no leaf category, or one unseen in training, contributes a
    # count and a sum of zero, so the shrunk value is exactly the global mean
    s_all = np.array([sums.get(c, 0.0) if h else 0.0 for c, h in zip(leaf, has_cat)],
                     dtype=float)
    c_all = np.array([tr_counts.get(c, 0) if h else 0 for c, h in zip(leaf, has_cat)],
                     dtype=float)
    f = (s_all + SHRINK * gm) / (c_all + SHRINK)
    s = np.nan_to_num(sums.reindex(leaf[tr]).values.astype(float), nan=0.0)
    c = np.nan_to_num(size_of_tr_row, nan=0.0)
    own = np.where(c > 0, y[tr], 0.0)
    f[tr] = (s - own + SHRINK * gm) / (np.maximum(c - 1, 0) + SHRINK)
    return f


FEATS = {"A0 as published": feat_A0(), "A1 leave-one-out": feat_A1(),
         "A2 leave-one-out with shrinkage": feat_A2(), "A3 no category feature": None}

# the asymmetry the reviewer names, in one number per construction
print("\ncorrelation between the category feature and the product's own declared FVL value")
OUT["feature_target_correlation"] = {}
for name, f in FEATS.items():
    if f is None:
        continue
    rtr = float(np.corrcoef(f[tr], y[tr])[0, 1])
    rte = float(np.corrcoef(f[te], y[te])[0, 1])
    OUT["feature_target_correlation"][name] = {"train": rtr, "test": rte, "gap": rtr - rte}
    print(f"  {name:32} training {rtr:.3f}   held out {rte:.3f}   gap {rtr-rte:+.3f}")

# ---------------------------------------------------------------- part 2 ----
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
tfidf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tfidf.fit(df.ingredients_text.iloc[tr])
Xtxt = tfidf.transform(df.ingredients_text)


def build(rows, f):
    blocks = [sp.csr_matrix(Xnum[rows]), Xtxt[rows]]
    if f is not None:
        blocks.append(sp.csr_matrix(f[rows].reshape(-1, 1)))
    return sp.hstack(blocks).tocsr()


def metrics(pred_grade, mask):
    t = np.array([G2I[x] for x in true_grade[te][mask]])
    p = np.array([G2I[x] for x in pred_grade[mask]])
    acc = float((p == t).mean())
    qwk = (float(cohen_kappa_score(t, p, weights="quadratic"))
           if len(set(t)) > 1 and len(set(p)) > 1 else None)
    return acc, qwk


rng = np.random.RandomState(RNG)
BOOT = [rng.choice(np.arange(len(te)), size=len(te), replace=True) for _ in range(B)]
ALL = np.ones(len(te), bool)
MASKS = {"all": ALL, "fvl_sensitive": S1[te], "fvl_dependent": DEP[te]}

print("\nfitting arms ...", flush=True)
RES, GRADES = {}, {}
for name, f in FEATS.items():
    m = lgb.LGBMRegressor(**HP).fit(build(tr, f), y[tr])
    fvl_hat = np.clip(m.predict(build(te, f)), 0, 100)
    g = np.array([grade_of(i, v) for i, v in zip(te, fvl_hat)])
    GRADES[name] = g
    r = {"fvl_mae": float(mean_absolute_error(y[te], fvl_hat))}
    for mk, mask in MASKS.items():
        a, q = metrics(g, mask)
        r[f"acc_{mk}"], r[f"qwk_{mk}"], r[f"n_{mk}"] = a, q, int(mask.sum())
    RES[name] = r
    print(f"  {name:32} FVL MAE={r['fvl_mae']:5.2f}  all={r['acc_all']:.3f}  "
          f"sensitive={r['acc_fvl_sensitive']:.3f}  dependent={r['acc_fvl_dependent']:.3f}")

OUT["arms"] = RES


def paired(a, b, mask):
    t = np.array([G2I[x] for x in true_grade[te]])
    pa = np.array([G2I[x] for x in GRADES[a]])
    pb = np.array([G2I[x] for x in GRADES[b]])
    vals = []
    for bs in BOOT:
        s = bs[mask[bs]]
        if len(s) < 2:
            continue
        vals.append((pa[s] == t[s]).mean() - (pb[s] == t[s]).mean())
    v = np.array(vals)
    return {"delta": float((pa[mask] == t[mask]).mean() - (pb[mask] == t[mask]).mean()),
            "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}


print("\npaired differences against the published construction")
OUT["deltas_vs_A0"] = {}
for name in list(FEATS)[1:]:
    OUT["deltas_vs_A0"][name] = {}
    for mk, mask in MASKS.items():
        d = paired(name, "A0 as published", mask)
        OUT["deltas_vs_A0"][name][mk] = d
        print(f"  {name:32} {mk:14} {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")

# ---------------------------------------------------------------- part 3 ----
print("\nfeature attribution for the category feature ...", flush=True)
# TreeSHAP values come from LightGBM itself, so the shap package is not needed
OUT["attribution"] = {}
for name in ["A0 as published", "A1 leave-one-out"]:
    f = FEATS[name]
    m = lgb.LGBMRegressor(**HP).fit(build(tr, f), y[tr])
    names = (NUM_COLS + ["text:" + t for t in tfidf.get_feature_names_out()]
             + ["category-mean FVL"])
    gain = m.booster_.feature_importance(importance_type="gain")
    rank_gain = int(1 + (gain > gain[-1]).sum())
    # LightGBM computes exact TreeSHAP contributions directly; the last column
    # of the result is the expected value, so it is dropped
    # sparse input makes LightGBM return sparse contributions, sometimes wrapped
    # in a list, so normalize to a dense array first
    sv = m.booster_.predict(build(te, f), pred_contrib=True)
    if isinstance(sv, list):
        sv = sv[0]
    sv = sv.toarray() if sp.issparse(sv) else np.asarray(sv)
    msv = np.abs(sv[:, :-1]).mean(axis=0).ravel()
    rank_shap = int(1 + (msv > msv[-1]).sum())
    OUT["attribution"][name] = {
        "gain_rank_of_category_feature": rank_gain,
        "gain_share_pct": float(100 * gain[-1] / gain.sum()),
        "shap_rank_of_category_feature": rank_shap,
        "mean_abs_shap": float(msv[-1]),
        "mean_abs_shap_top_other": float(np.sort(msv)[-2]),
        "n_features": len(names)}
    print(f"  {name:32} gain rank {rank_gain} ({100*gain[-1]/gain.sum():.1f}% of total gain), "
          f"SHAP rank {rank_shap}, mean |SHAP| {msv[-1]:.3f}")

# ------------------------------------------------- transport, same question --
print("\nFrance to non-French transport, published versus leave-one-out ...", flush=True)
is_fr = df.country1.fillna("").str.contains("france").values
tr_f, te_f = np.where(is_fr)[0], np.where(~is_fr)[0]
gm_f = float(y[tr_f].mean())
cnt_f = pd.Series(leaf[tr_f]).value_counts()
sum_f = pd.Series(y[tr_f], index=leaf[tr_f]).groupby(level=0).sum()
base_f = pd.Series(leaf).map(sum_f / cnt_f).fillna(gm_f).values.astype(float)
size_f = cnt_f.reindex(leaf[tr_f]).values.astype(float)
loo_f = base_f.copy()
with np.errstate(invalid="ignore", divide="ignore"):
    v = (sum_f.reindex(leaf[tr_f]).values.astype(float) - y[tr_f]) / (size_f - 1)
loo_f[tr_f] = np.where(size_f > 1, v, gm_f)

# the text vocabulary must be fitted on the France partition, as in
# pilot_transport.py, or the transport arm would see held-out vocabulary
tfidf_f = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tfidf_f.fit(df.ingredients_text.iloc[tr_f])
Xtxt_f = tfidf_f.transform(df.ingredients_text)


def build_f(rows, f):
    return sp.hstack([sp.csr_matrix(Xnum[rows]), Xtxt_f[rows],
                      sp.csr_matrix(f[rows].reshape(-1, 1))]).tocsr()


OUT["transport"] = {}
codes_f = {}
t_f = np.array([G2I[x] for x in true_grade[te_f]])
sm_f = S1[te_f]
for nm, f in (("A0 as published", base_f), ("A1 leave-one-out", loo_f)):
    m = lgb.LGBMRegressor(**HP).fit(build_f(tr_f, f), y[tr_f])
    hat = np.clip(m.predict(build_f(te_f, f)), 0, 100)
    g = np.array([grade_of(i, vv) for i, vv in zip(te_f, hat)])
    p = np.array([G2I[x] for x in g])
    codes_f[nm] = p
    OUT["transport"][nm] = {"acc_all": float((p == t_f).mean()),
                            "acc_fvl_sensitive": float((p[sm_f] == t_f[sm_f]).mean()),
                            "n_sensitive": int(sm_f.sum()),
                            "fvl_mae": float(mean_absolute_error(y[te_f], hat))}
    print(f"  {nm:32} all={(p==t_f).mean():.3f}  sensitive={(p[sm_f]==t_f[sm_f]).mean():.3f}")

rng_f = np.random.RandomState(RNG)
pa, pb = codes_f["A1 leave-one-out"], codes_f["A0 as published"]
vals = []
for _ in range(B):
    bs = rng_f.choice(np.arange(len(te_f)), size=len(te_f), replace=True)
    s = bs[sm_f[bs]]
    if len(s) < 2:
        continue
    vals.append((pa[s] == t_f[s]).mean() - (pb[s] == t_f[s]).mean())
v = np.array(vals)
OUT["transport"]["delta_A1_minus_A0_fvl_sensitive"] = {
    "delta": float((pa[sm_f] == t_f[sm_f]).mean() - (pb[sm_f] == t_f[sm_f]).mean()),
    "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
_d = OUT["transport"]["delta_A1_minus_A0_fvl_sensitive"]
print(f"  paired A1 - A0, FVL-sensitive: {_d['delta']:+.3f} [{_d['lo']:+.3f}, {_d['hi']:+.3f}]")

with open("data/category_feature_audit.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
print("\n[written] data/category_feature_audit.json")
