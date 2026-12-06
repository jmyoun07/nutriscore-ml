#!/usr/bin/env python3
"""
Repeated and nested grouped cross-validation, with linear and multilingual-embedding comparators
(Reviewer 2, comment 12).

(1) Repeated cross-validation. Five-fold cross-validation, repeated five times with different
    seeds, under two schemes: product-level folds stratified by reference grade, and brand-grouped
    folds (StratifiedGroupKFold on the brand groups of related_products_audit.py), so that no brand
    is split across training and evaluation. In every fold every arm is refitted on the training
    folds only (TF-IDF vocabulary, scaler, category means, keyword rule, models).
(2) Nested cross-validation. Brand-grouped five-fold outer loop (seed 0); inside each outer
    training set, a brand-grouped three-fold inner loop selects the hyperparameters of each fitted
    arm by FVL-dependent grade accuracy, and the selected configuration is refitted on the whole
    outer training set and scored on the outer fold. The untuned configuration is scored on the
    same outer folds for comparison.

Arms that estimate the FVL value pass it, clipped to 0-100, to the official scorer:
  Two-stage gradient boosting (reported)  LightGBM on nutrients and ingredient-text TF-IDF
  Linear, TF-IDF                          ridge regression on standardized nutrients and TF-IDF
  Multilingual embedding, linear          ridge regression on standardized nutrients and the
                                          sentence embedding of the ingredient statement
  Multilingual embedding, boosting        LightGBM on nutrients and the sentence embedding
  Category-mean imputation, zero substitution, ingredient-keyword rule, operator's estimate
and one arm predicts the grade directly:
  Direct linear classifier                multinomial logistic regression on standardized
                                          nutrients, TF-IDF and the category flags
Grades are computed from the FVL point band, which is exact (asserted against the scorer).

Run: python scripts/cv_comparators.py
Reads data/declared_dataset.parquet, data/product_groups.parquet, data/ingredient_embeddings.npz
Writes data/cv_comparators.json
"""
import sys, os, re, json, time, warnings, itertools
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
import lightgbm as lgb
from nutriscore_2023 import NutriInput, flags_from_categories, compute_score_2023, compute_grade_2023

warnings.filterwarnings("ignore")
T0 = time.time()
log = lambda s: print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)
K, REPEATS, K_IN = 5, 5, 3
GR = "abcde"
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
FLAG_KEYS = ["is_beverage", "is_water", "is_cheese", "is_fat_oil_nuts_seeds",
             "is_red_meat_product", "has_non_nutritive_sweetener"]
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,        # as reported
          colsample_bytree=0.6, random_state=42, n_jobs=6, verbose=-1)

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df.fvl_declared.between(0, 100)].reset_index(drop=True)
n = len(df)
flags = [flags_from_categories(ct, sw) for ct, sw in zip(df.categories_tags, df.sweet)]
y = df.fvl_declared.values.astype(float)
op = df.fvl_operator_estimate.values.astype(float)


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat, salt=r.salt,
                   fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return GR.index(compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"], fl["is_water"],
                                       fl["is_fat_oil_nuts_seeds"]))


GB = np.array([[grade_of(i, v) for v in (0.0, 50.0, 70.0, 90.0)] for i in range(n)])
band = lambda v: np.select([v > 80, v > 60, v > 40], [3, 2, 1], 0)
gr = lambda rows, v: GB[rows, band(np.asarray(v, float))]
ref = gr(np.arange(n), y)
assert all(grade_of(i, y[i]) == ref[i] for i in np.random.default_rng(0).choice(n, 300, replace=False))
g0, g100 = GB[:, 0], GB[:, 3]
DEP, SENS = g0 != g100, ref != g0
log(f"n = {n:,}; FVL-dependent {DEP.sum():,}; FVL-sensitive {SENS.sum():,}")

G = pd.read_parquet("data/product_groups.parquet")
assert (G.code.values == df.code.astype(str).values).all()
BRAND = G.brand.values
EM = np.load("data/ingredient_embeddings.npz", allow_pickle=True)
assert (EM["codes"] == df.code.astype(str).values).all()
EMB = EM["embeddings"].astype(float)
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
Xflags = np.array([[float(fl[k]) for k in FLAG_KEYS] for fl in flags])
OP_GRADE = np.where(np.isnan(op), g0, gr(np.arange(n), np.nan_to_num(op)))

KW = (r"(fruit|vegetable|legume|tomato|apple|orange|carrot|potato|pea|bean|lentil|nut|almond|"
      r"fraise|pomme|tomate|légume|fruits|carotte|haricot|noiset|amande|olive|pomme de terre|"
      r"oignon|onion|spinach|épinard)")


def kw_density(t):
    t = (t or "").lower(); toks = re.findall(r"[a-zà-ÿ]+", t)
    return len(re.findall(KW, t)) / max(len(toks), 1) if toks else 0.0


KWD = np.array([kw_density(t) for t in df.ingredients_text])
TEXT = df.ingredients_text.fillna("").values
CAT = df.cat_leaf.values


class Fold:
    """Features of one training/evaluation split, fitted on the training rows only."""
    def __init__(self, trn):
        self.trn = trn
        self.tf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True).fit(TEXT[trn])
        self.sc = StandardScaler().fit(Xnum[trn])

    def tfidf(self, rows):
        return sp.hstack([sp.csr_matrix(Xnum[rows]), self.tf.transform(TEXT[rows])]).tocsr()

    def lin(self, rows, emb=False, fl=False):
        blocks = [sp.csr_matrix(self.sc.transform(Xnum[rows]))]
        blocks.append(sp.csr_matrix(EMB[rows]) if emb else self.tf.transform(TEXT[rows]))
        if fl:
            blocks.append(sp.csr_matrix(Xflags[rows]))
        return sp.hstack(blocks).tocsr()

    def emb(self, rows):
        return np.hstack([Xnum[rows], EMB[rows]])


DEFAULT = {"Two-stage gradient boosting (reported)": dict(num_leaves=63, n_estimators=400),
           "Linear, TF-IDF": dict(alpha=1.0), "Multilingual embedding, linear": dict(alpha=1.0),
           "Multilingual embedding, boosting": dict(num_leaves=63, n_estimators=400),
           "Direct linear classifier": dict(C=1.0)}
GRID = {"Two-stage gradient boosting (reported)": [dict(num_leaves=l, n_estimators=e) for l in (15, 63) for e in (200, 800)],
        "Linear, TF-IDF": [dict(alpha=a) for a in (0.1, 1.0, 10.0, 100.0)],
        "Multilingual embedding, linear": [dict(alpha=a) for a in (0.1, 1.0, 10.0, 100.0)],
        "Multilingual embedding, boosting": [dict(num_leaves=l, n_estimators=e) for l in (15, 63) for e in (200, 800)],
        "Direct linear classifier": [dict(C=c) for c in (0.1, 1.0, 10.0)]}
FITTED = list(DEFAULT)


def fit_arm(arm, F, evl, cfg):
    """Predicted grade for the rows evl, and the FVL estimate where the arm makes one."""
    trn = F.trn
    if arm == "Two-stage gradient boosting (reported)":
        m = lgb.LGBMRegressor(**{**HP, **cfg}).fit(F.tfidf(trn), y[trn]); h = m.predict(F.tfidf(evl))
    elif arm == "Linear, TF-IDF":
        m = Ridge(alpha=cfg["alpha"]).fit(F.lin(trn), y[trn]); h = m.predict(F.lin(evl))
    elif arm == "Multilingual embedding, linear":
        m = Ridge(alpha=cfg["alpha"]).fit(F.lin(trn, emb=True), y[trn]); h = m.predict(F.lin(evl, emb=True))
    elif arm == "Multilingual embedding, boosting":
        m = lgb.LGBMRegressor(**{**HP, **cfg}).fit(F.emb(trn), y[trn]); h = m.predict(F.emb(evl))
    elif arm == "Direct linear classifier":
        m = LogisticRegression(C=cfg["C"], max_iter=400).fit(F.lin(trn, fl=True), ref[trn])
        return m.predict(F.lin(evl, fl=True)), None
    h = np.clip(h, 0, 100)
    return gr(evl, h), h


def baselines(trn, evl):
    cm = pd.Series(y[trn]).groupby(CAT[trn]).mean()
    cmh = pd.Series(CAT[evl]).map(cm).fillna(y[trn].mean()).values
    kf = np.polyfit(KWD[trn], y[trn], 1)
    return {"Category-mean imputation": gr(evl, cmh), "Zero substitution": g0[evl],
            "Ingredient-keyword rule": gr(evl, np.clip(np.polyval(kf, KWD[evl]), 0, 100)),
            "Operator estimate": OP_GRADE[evl]}


ARMS = FITTED + ["Category-mean imputation", "Zero substitution", "Ingredient-keyword rule", "Operator estimate"]


def acc(pred, rows=None):
    m = np.ones(n, bool) if rows is None else rows
    return {"all": float((pred[m] == ref[m]).mean()), "fvl_dependent": float((pred[m & DEP] == ref[m & DEP]).mean()),
            "fvl_sensitive": float((pred[m & SENS] == ref[m & SENS]).mean())}


def splitter(scheme, seed, k=K):
    if scheme == "product-level":
        return lambda rows: StratifiedKFold(k, shuffle=True, random_state=seed).split(rows, ref[rows])
    return lambda rows: StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(rows, ref[rows], BRAND[rows])


OUT = {"folds": K, "repeats": REPEATS, "inner_folds": K_IN, "n": n, "n_fvl_dependent": int(DEP.sum()),
       "n_fvl_sensitive": int(SENS.sum()), "embedding_model": str(EM["model"]), "embedding_revision": str(EM["revision"]),
       "repeated": {}, "nested": {}}
allr = np.arange(n)
for scheme in ("product-level", "brand-grouped"):
    reps = []
    for r in range(REPEATS):
        P = {a: np.full(n, -1) for a in ARMS}; MAE = {a: [] for a in FITTED}
        for trn, evl in splitter(scheme, r)(allr):
            F = Fold(trn)
            for a in FITTED:
                p, h = fit_arm(a, F, evl, DEFAULT[a]); P[a][evl] = p
                if h is not None:
                    MAE[a].append(np.abs(h - y[evl]).sum())
            for a, p in baselines(trn, evl).items():
                P[a][evl] = p
        assert all((P[a] >= 0).all() for a in ARMS)
        reps.append({a: acc(P[a]) for a in ARMS})
        for a in FITTED:
            if MAE[a]:
                reps[-1][a]["fvl_mae"] = float(sum(MAE[a]) / n)
        log(f"{scheme} repeat {r}: " + "  ".join(f"{a[:14]} {reps[-1][a]['fvl_dependent']:.3f}" for a in ARMS))
    S = {}
    for a in ARMS:
        S[a] = {}
        for k in reps[0][a]:
            v = np.array([x[a][k] for x in reps])
            S[a][k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}
        for b in ("Category-mean imputation", "Two-stage gradient boosting (reported)"):
            if a != b:
                for k in ("all", "fvl_dependent", "fvl_sensitive"):
                    v = np.array([x[a][k] - x[b][k] for x in reps])
                    S[a][f"minus {b}: {k}"] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    OUT["repeated"][scheme] = S
    json.dump(OUT, open("data/cv_comparators.json", "w", encoding="utf-8"), indent=1)

# ---- nested: brand-grouped outer (seed 0), brand-grouped inner, selection by FVL-dependent accuracy
NP = {a: np.full(n, -1) for a in FITTED}; NU = {a: np.full(n, -1) for a in FITTED}
CHOSEN = {a: [] for a in FITTED}
for o, (otr, oev) in enumerate(splitter("brand-grouped", 0)(allr)):
    inner = list(splitter("brand-grouped", 100 + o, K_IN)(otr))
    inner = [(otr[a], otr[b]) for a, b in inner]
    IF = [Fold(a) for a, _ in inner]
    for a in FITTED:
        score = []
        for cfg in GRID[a]:
            hits = tot = 0
            for F, (itr, iev) in zip(IF, inner):
                p, _ = fit_arm(a, F, iev, cfg); m = DEP[iev]
                hits += int((p[m] == ref[iev][m]).sum()); tot += int(m.sum())
            score.append(hits / tot)
        best = GRID[a][int(np.argmax(score))]
        CHOSEN[a].append({"config": best, "inner_scores": [round(s, 4) for s in score]})
        F = Fold(otr)
        NP[a][oev] = fit_arm(a, F, oev, best)[0]
        NU[a][oev] = fit_arm(a, F, oev, DEFAULT[a])[0]
    log(f"nested outer fold {o}: " + "  ".join(f"{a[:14]} {CHOSEN[a][-1]['config']}" for a in FITTED))
for a in FITTED:
    OUT["nested"][a] = {"tuned": acc(NP[a]), "untuned_same_folds": acc(NU[a]), "chosen": CHOSEN[a]}
json.dump(OUT, open("data/cv_comparators.json", "w", encoding="utf-8"), indent=1)
for sch, S in OUT["repeated"].items():
    print(f"\n=== repeated {K}-fold x {REPEATS}, {sch} ===")
    for a in ARMS:
        print(f"  {a:42} all {S[a]['all']['mean']:.3f}  dep {S[a]['fvl_dependent']['mean']:.3f} "
              f"[{S[a]['fvl_dependent']['min']:.3f}-{S[a]['fvl_dependent']['max']:.3f}]  sens {S[a]['fvl_sensitive']['mean']:.3f}")
print("\n=== nested (brand-grouped) ===")
for a in FITTED:
    x = OUT["nested"][a]
    print(f"  {a:42} tuned dep {x['tuned']['fvl_dependent']:.3f} untuned dep {x['untuned_same_folds']['fvl_dependent']:.3f}")
log("[written] data/cv_comparators.json")
