#!/usr/bin/env python3
"""
Three-way stratification of the held-out test set by how the FVL value can
affect the grade (Reviewer 2, comment 1).

The grade returned by the official algorithm is monotone non-decreasing in the
FVL value, so for each product the grades attainable over the admissible range
form the band between grade(FVL = 0), the worst attainable grade, and
grade(FVL = 100), the best attainable grade. Three strata follow:

  S1 zero-sensitive          grade(true FVL) != grade(0)
                             substituting zero already changes the grade; this
                             is the subgroup the manuscript reported
  S2 overestimation-exposed  grade(0) != grade(100) but grade(true) == grade(0)
                             zero substitution leaves the grade correct, yet an
                             estimate above the true value can still cross a
                             threshold; monotonicity means only an overestimate
                             can do so
  S3 FVL-invariant           grade(0) == grade(100)
                             no admissible FVL value changes the grade, so every
                             method that scores through the official algorithm
                             returns the reference grade by construction

S1 is a subset of the products with grade(0) != grade(100), because a constant
band forces grade(true) == grade(0).

Run: python fvl_strata.py ; writes data/fvl_strata.json
"""
# The category-mean FVL feature was removed from the estimator: it put each
# training product's own declared value into the mean that product then received,
# and category_feature_audit.py shows the feature contributes nothing once that
# leak is removed. The category mean remains as an imputation BASELINE.
import sys, os, json, re, warnings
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
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
FLAG_KEYS = ["is_beverage", "is_water", "is_cheese", "is_fat_oil_nuts_seeds",
             "is_red_meat_product", "has_non_nutritive_sweetener"]

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
flags_list = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]
y_fvl = df.fvl_declared.values
idx = np.arange(n)


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags_list[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])


true_grade = np.array([grade_of(i, y_fvl[i]) for i in idx])
g0 = np.array([grade_of(i, 0.0) for i in idx])
g100 = np.array([grade_of(i, 100.0) for i in idx])

# sanity: the band must be monotone, grade(100) never worse than grade(0)
assert all(G2I[a] <= G2I[b] for a, b in zip(g100, g0)), "band is not monotone"

S1 = true_grade != g0                      # zero-sensitive
S3 = g0 == g100                            # FVL-invariant
S2 = (~S1) & (~S3)                         # overestimation-exposed
assert not (S1 & S3).any(), "a zero-sensitive product cannot be FVL-invariant"
assert (S1 | S2 | S3).all() and (S1.astype(int) + S2 + S3 == 1).all()

tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)
y_idx = np.array([G2I[g] for g in true_grade])

print(f"modeling sample n = {n:,}")
for nm, m in (("S1 zero-sensitive", S1), ("S2 overestimation-exposed", S2),
              ("S3 FVL-invariant", S3)):
    print(f"  {nm:28} {m.sum():>7,} ({100*m.mean():5.1f}%)   "
          f"held-out {m[te].sum():>5,} ({100*m[te].mean():5.1f}%)")
print(f"  {'FVL-dependent (S1 + S2)':28} {(S1|S2).sum():>7,} "
      f"({100*(S1|S2).mean():5.1f}%)   held-out {(S1|S2)[te].sum():>5,}")

# ---------------- features, identical to the two-stage and direct arms --------
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
tfidf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tfidf.fit(df.ingredients_text.iloc[tr])
Xtxt = tfidf.transform(df.ingredients_text)
cat_mean = df.iloc[tr].groupby("cat_leaf")["fvl_declared"].mean()
gmean = y_fvl[tr].mean()
cat_feat = df.cat_leaf.map(cat_mean).fillna(gmean).values.reshape(-1, 1)
Xflags = np.array([[float(fl[k]) for k in FLAG_KEYS] for fl in flags_list])
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)


def build(rows, with_flags=False):
    blocks = [sp.csr_matrix(Xnum[rows]), Xtxt[rows]]
    if with_flags:
        blocks.append(sp.csr_matrix(Xflags[rows]))
    return sp.hstack(blocks).tocsr()


KW = (r"(fruit|vegetable|legume|tomato|apple|orange|carrot|potato|pea|bean|lentil|nut|almond|"
      r"fraise|pomme|tomate|légume|fruits|carotte|haricot|noiset|amande|olive|pomme de terre|"
      r"oignon|onion|spinach|épinard)")


def kw_density(t):
    t = (t or "").lower()
    toks = re.findall(r"[a-zà-ÿ]+", t)
    return len(re.findall(KW, t)) / max(len(toks), 1) if toks else 0.0


kwd = np.array([kw_density(t) for t in df.ingredients_text])

print("\nfitting arms ...", flush=True)
reg_full = lgb.LGBMRegressor(**HP).fit(build(tr), y_fvl[tr])
reg_nut = lgb.LGBMRegressor(**HP).fit(sp.csr_matrix(Xnum[tr]), y_fvl[tr])
clf_d3 = lgb.LGBMClassifier(objective="multiclass", num_class=5, **HP).fit(
    build(tr, True), y_idx[tr])
kw_fit = np.clip(np.polyfit(kwd[tr], y_fvl[tr], 1), -1e6, 1e6)

FVL_HAT = {
    "Zero substitution": np.zeros(len(te)),
    "Ingredient-keyword rule": np.clip(np.polyval(kw_fit, kwd[te]), 0, 100),
    "Category-mean imputation": df.cat_leaf.iloc[te].map(cat_mean).fillna(gmean).values,
    "Nutrients only (ML)": np.clip(reg_nut.predict(sp.csr_matrix(Xnum[te])), 0, 100),
    "Full model (two-stage)": np.clip(reg_full.predict(build(te)), 0, 100),
}
PRED = {k: np.array([grade_of(i, f) for i, f in zip(te, v)]) for k, v in FVL_HAT.items()}
PRED["Direct classifier (D3)"] = np.array(
    [GR[int(k)] for k in clf_d3.predict(build(te, True))])
ORDER = list(FVL_HAT) + ["Direct classifier (D3)"]


def acc_qwk(mask, pred):
    t = np.array([G2I[x] for x in true_grade[te][mask]])
    p = np.array([G2I[x] for x in pred[mask]])
    acc = float((p == t).mean()) if len(t) else float("nan")
    qwk = (float(cohen_kappa_score(t, p, weights="quadratic"))
           if len(set(t)) > 1 and len(set(p)) > 1 else None)
    return acc, qwk


STRATA = [("S1 zero-sensitive", S1[te]), ("S2 overestimation-exposed", S2[te]),
          ("S3 FVL-invariant", S3[te]), ("S1 + S2 FVL-dependent", (S1 | S2)[te]),
          ("All held-out products", np.ones(len(te), bool))]

rng = np.random.RandomState(RNG)
BOOT = [rng.choice(np.arange(len(te)), size=len(te), replace=True) for _ in range(B)]


def boot_ci(mask, pred):
    t = np.array([G2I[x] for x in true_grade[te]])
    p = np.array([G2I[x] for x in pred])
    vals = []
    for bs in BOOT:
        s = bs[mask[bs]]
        if len(s) < 2:
            continue
        vals.append((p[s] == t[s]).mean())
    v = np.array(vals)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot_delta(mask, a, b):
    """Paired bootstrap of the accuracy difference between two arms.

    Both arms are scored on the same resampled products, so the interval is not
    the overlap of the two marginal intervals.
    """
    t = np.array([G2I[x] for x in true_grade[te]])
    pa = np.array([G2I[x] for x in PRED[a]])
    pb = np.array([G2I[x] for x in PRED[b]])
    vals = []
    for bs in BOOT:
        s = bs[mask[bs]]
        if len(s) < 2:
            continue
        vals.append((pa[s] == t[s]).mean() - (pb[s] == t[s]).mean())
    v = np.array(vals)
    return {"delta": float((pa[mask] == t[mask]).mean() - (pb[mask] == t[mask]).mean()),
            "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}


OUT = {"modeling_sample_n": int(n), "test_n": int(len(te)),
       "strata_n": {k: {"modeling": int(m.sum()), "test": int(m[te].sum())}
                    for k, m in (("S1", S1), ("S2", S2), ("S3", S3))},
       "strata": {}}

for label, mask in STRATA:
    OUT["strata"][label] = {"n": int(mask.sum()), "arms": {}}
    print(f"\n=== {label} (n={mask.sum():,}) ===")
    for k in ORDER:
        a, q = acc_qwk(mask, PRED[k])
        lo, hi = boot_ci(mask, PRED[k])
        moved = int((PRED[k][mask] != true_grade[te][mask]).sum())
        OUT["strata"][label]["arms"][k] = {"acc": a, "qwk": q, "acc_lo": lo, "acc_hi": hi,
                                           "misgraded": moved}
        qs = f"{q:.3f}" if q is not None else "n/a"
        print(f"  {k:26} acc={a:.3f} [{lo:.3f}, {hi:.3f}]  QWK={qs:>5}  misgraded={moved:,}")

PAIRS = [("Full model (two-stage)", "Category-mean imputation"),
         ("Full model (two-stage)", "Zero substitution"),
         ("Full model (two-stage)", "Direct classifier (D3)")]
print("\n=== paired accuracy differences, by stratum ===")
for label, mask in STRATA:
    OUT["strata"][label]["deltas"] = {}
    for a, b in PAIRS:
        d = boot_delta(mask, a, b)
        OUT["strata"][label]["deltas"][f"{a} minus {b}"] = d
        print(f"  {label:26} {a.split(' (')[0]} - {b.split(' (')[0]:24} "
              f"{d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")

# ---- the mechanism the reviewer describes, measured inside S2 ---------------
m2 = S2[te]
tg2 = true_grade[te][m2]
hat2 = FVL_HAT["Full model (two-stage)"][m2]
true2 = y_fvl[te][m2]
pred2 = PRED["Full model (two-stage)"][m2]
wrong = pred2 != tg2
over = hat2 > true2
OUT["s2_mechanism"] = {
    "n": int(m2.sum()),
    "misgraded_by_full_model": int(wrong.sum()),
    "misgraded_and_overestimated": int((wrong & over).sum()),
    "misgraded_and_underestimated": int((wrong & ~over).sum()),
    "mean_overestimate_among_misgraded": (float((hat2 - true2)[wrong].mean())
                                          if wrong.any() else None),
    "mean_true_fvl_among_misgraded": float(true2[wrong].mean()) if wrong.any() else None,
    "all_misgraded_moved_to_a_better_grade": bool(
        all(G2I[p] < G2I[t] for p, t in zip(pred2[wrong], tg2[wrong]))) if wrong.any() else None,
}
print("\n=== mechanism inside S2, full two-stage model ===")
for k, v in OUT["s2_mechanism"].items():
    print(f"  {k:38} {v}")

# ---- every scorer-based arm must be exact on S3 ------------------------------
m3 = S3[te]
exact_on_s3 = {k: bool((PRED[k][m3] == true_grade[te][m3]).all()) for k in FVL_HAT}
OUT["scorer_arms_exact_on_s3"] = exact_on_s3
OUT["direct_arm_exact_on_s3"] = bool(
    (PRED["Direct classifier (D3)"][m3] == true_grade[te][m3]).all())
print("\nevery FVL-estimating arm exact on S3:", all(exact_on_s3.values()))
print("direct classifier exact on S3:", OUT["direct_arm_exact_on_s3"])

# held-out grade predictions of every arm, for the per-grade metrics (per_grade_metrics.py)
_tp = pd.DataFrame({"code": df.code.iloc[te].astype(str).values, "reference_grade": true_grade[te],
                    "grade_at_fvl_0": g0[te], "grade_at_fvl_100": g100[te]})
for k in ORDER:
    _tp["pred: " + k] = PRED[k]
_tp.to_parquet("data/strata_test_predictions.parquet", index=False)

with open("data/fvl_strata.json", "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1)
print("\n[written] data/fvl_strata.json")
