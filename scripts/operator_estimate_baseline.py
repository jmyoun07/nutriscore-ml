#!/usr/bin/env python3
"""
The operator's own ingredient-based FVL estimate as a comparator (revision,
Reviewer 1 comments 1-2).

With the corrected field rule, the operator's estimate from the ingredient list
(recipe estimator, stored under fruits-vegetables-legumes when no value was entered)
is available beside the declared value for almost every product of the modeling
sample. It is the strongest deterministic comparator available to a label-only
calculator inside Open Food Facts, so the held-out products are scored here with
that estimate passed through the same version-pinned scorer, on the identical
partition, and compared with the reported estimator by product-level bootstrap.

Run: python scripts/operator_estimate_baseline.py
Writes data/operator_estimate_baseline.json
"""
import sys, os, json, warnings
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

warnings.filterwarnings("ignore")
RNG, B = 42, 2000
G2I = {g: i for i, g in enumerate("abcde")}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
y = df.fvl_declared.values.astype(float)
op = np.clip(df.fvl_operator_estimate.values.astype(float), 0, 100)  # stored values above 100 (or below 0) are clipped to the admissible range, as the model's are
has_op = ~np.isnan(op)
flags = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return G2I[compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                                  fl["is_water"], fl["is_fat_oil_nuts_seeds"])]


idx = np.arange(n)
true = np.array([grade_of(i, y[i]) for i in idx])
g0 = np.array([grade_of(i, 0.0) for i in idx])
g100 = np.array([grade_of(i, 100.0) for i in idx])
sens = true != g0
dep = g0 != g100
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG,
                          stratify=np.array(list("abcde"))[true])
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
tf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tf.fit(df.ingredients_text.iloc[tr])
Xt = tf.transform(df.ingredients_text)
build = lambda rows: sp.hstack([sp.csr_matrix(Xnum[rows]), Xt[rows]]).tocsr()
print("fitting the reported estimator ...", flush=True)
hat = np.clip(lgb.LGBMRegressor(**HP).fit(build(tr), y[tr]).predict(build(te)), 0, 100)
pred_m = np.array([grade_of(i, v) for i, v in zip(te, hat)])
# operator estimate; where the operator has none, fall back to zero (its own convention)
op_te = np.where(has_op[te], op[te], 0.0)
pred_o = np.array([grade_of(i, v) for i, v in zip(te, op_te)])
t = true[te]
ok_m, ok_o = pred_m == t, pred_o == t
S, Dm = sens[te], dep[te]

OUT = dict(n_modeling=int(n), operator_estimate_available=int(has_op.sum()),
           operator_estimate_available_pct=float(100 * has_op.mean()), test_n=int(len(te)),
           test_with_operator_estimate=int(has_op[te].sum()))
# agreement of the operator estimate with the declared value (modeling sample)
d = np.abs(op[has_op] - y[has_op])
OUT["agreement_modeling_sample"] = dict(
    n=int(has_op.sum()), mae=float(d.mean()), median_abs=float(np.median(d)),
    pearson_r=float(np.corrcoef(op[has_op], y[has_op])[0, 1]),
    within_10_pct=float(100 * (d <= 10).mean()), at_least_25_pct=float(100 * (d >= 25).mean()),
    grade_agreement_pct=float(100 * np.mean([grade_of(i, op[i]) == true[i]
                                             for i in np.where(has_op)[0]])))


def qwk(a, b):
    return float(cohen_kappa_score(a, b, weights="quadratic")) if len(set(a) | set(b)) > 1 else 1.0


def block(mask):
    rows = np.where(mask)[0]
    rng = np.random.RandomState(RNG)
    bm, bo, bd = [], [], []
    for _ in range(B):
        s = rng.choice(rows, len(rows), replace=True)
        bm.append(ok_m[s].mean()); bo.append(ok_o[s].mean()); bd.append(ok_m[s].mean() - ok_o[s].mean())
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(n=int(len(rows)), acc_model=float(ok_m[rows].mean()), acc_model_ci=ci(bm),
                acc_operator=float(ok_o[rows].mean()), acc_operator_ci=ci(bo),
                qwk_model=qwk(t[rows], pred_m[rows]), qwk_operator=qwk(t[rows], pred_o[rows]),
                delta=float(ok_m[rows].mean() - ok_o[rows].mean()), delta_ci=ci(bd),
                fvl_mae_model=float(np.abs(hat[rows] - y[te][rows]).mean()),
                fvl_mae_operator=float(np.abs(op_te[rows] - y[te][rows]).mean()))


OUT["fvl_sensitive"] = block(S)
OUT["fvl_dependent"] = block(Dm)
OUT["all"] = block(np.ones(len(te), bool))
OUT["operator_overestimates_misgraded_in_S2"] = int(((~S) & Dm & ~ok_o & (op_te > y[te])).sum())
with open("data/operator_estimate_baseline.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
print(json.dumps(OUT, indent=1))
