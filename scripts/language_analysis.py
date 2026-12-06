#!/usr/bin/env python3
"""
Results by language of the ingredient statement, and a multilingual-embedding sensitivity analysis
(Reviewer 2, comment 15).

(1) Language composition of the text the reported TF-IDF vocabulary was fitted on (training partition of
    the reported split) and of the held-out test set.
(2) Reported held-out test set by language (French, Spanish, English, other): accuracy of the reported
    two-stage model, category-mean imputation, zero substitution and the operator's estimate, overall,
    FVL-dependent and FVL-sensitive; FVL MAE; paired differences with a cluster bootstrap over groups of
    related products (as in operator_paired_comparison.py).
(3) Out-of-fold results by language from data/paired_predictions.parquet (product-level and
    brand-grouped cross-validation of the reported model; operator_paired_comparison.py).
(4) Multilingual embedding, all languages in training: product-level and brand-grouped 5-fold
    cross-validation (seed 0, the first repeat of cv_comparators.py), reported TF-IDF model against
    gradient boosting on the multilingual sentence embedding (embed_ingredients.py), by language.
(5) Language transfer: every arm fitted on the products whose ingredient statement is in French only,
    and evaluated on all other products, by language. The TF-IDF vocabulary is then French; the
    multilingual embedding maps statements in every language into one space. Vocabulary coverage of the
    French-fitted and of the reported vocabulary is reported by language.

Run from "raw data": PYTHONPATH=scripts python scripts/language_analysis.py
Reads data/declared_dataset.parquet, declared_meta.parquet, paired_predictions.parquet,
strata_test_predictions.parquet, product_groups.parquet, ingredient_embeddings.npz
Writes data/language_analysis.json
"""
import sys, os, json, time, warnings
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from nutriscore_2023 import NutriInput, flags_from_categories, compute_score_2023, compute_grade_2023

warnings.filterwarnings("ignore")
T0 = time.time()
log = lambda s: print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)
GR = "abcde"
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,        # as reported
          colsample_bytree=0.6, random_state=42, n_jobs=6, verbose=-1)
B, SEED = 2000, 42
LANGS = ("fr", "es", "en", "other")
LNAME = {"fr": "French", "es": "Spanish", "en": "English", "other": "Other"}

# ---- data (as in cv_comparators.py) ---------------------------------------------------------
df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df.fvl_declared.between(0, 100)].reset_index(drop=True)
n = len(df)
code = df.code.astype(str).values
flags = [flags_from_categories(ct, sw) for ct, sw in zip(df.categories_tags, df.sweet)]
y = df.fvl_declared.values.astype(float)
op = np.clip(df.fvl_operator_estimate.values.astype(float), 0, 100)  # stored values above 100 (or below 0) are clipped to the admissible range, as the model's are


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
g0, g100 = GB[:, 0], GB[:, 3]
DEP, SENS = g0 != g100, ref != g0
OP_GRADE = np.where(np.isnan(op), g0, gr(np.arange(n), np.nan_to_num(op)))
OP0 = np.nan_to_num(op)   # zero where no estimate is stored, as in the grade and in Table 3
log(f"n = {n:,}; FVL-dependent {DEP.sum():,}; FVL-sensitive {SENS.sum():,}")

M = pd.read_parquet("data/declared_meta.parquet").drop_duplicates("code")
M["code"] = M.code.astype(str)
lang_raw = pd.Series(code).map(M.set_index("code").lang).fillna("").values
LANG = np.where(np.isin(lang_raw, LANGS[:3]), lang_raw, "other")
G = pd.read_parquet("data/product_groups.parquet")
assert (G.code.values == code).all()
BRAND, CLU = G.brand.values, pd.factorize(G.recipe_family_or_packer.values)[0]
EM = np.load("data/ingredient_embeddings.npz", allow_pickle=True)
assert (EM["codes"] == code).all()
EMB = EM["embeddings"].astype(float)
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
TEXT = df.ingredients_text.fillna("").values
CAT = df.cat_leaf.values
P = pd.read_parquet("data/paired_predictions.parquet")
assert (P.code.astype(str).values == code).all()
TE = P.in_reported_test_set.values.astype(bool)
assert (P.reference_grade.str.lower().map(GR.index).values == ref).all()


def boot_diff(ca, cb, rows, seed=SEED):
    """Paired difference in accuracy (ca - cb, 0/1 arrays over all products) on rows, with a percentile
    interval from a bootstrap that resamples the clusters of related products."""
    rows = np.flatnonzero(rows)
    if len(rows) == 0:
        return None
    d = (ca[rows].astype(float) - cb[rows].astype(float))
    cl = pd.factorize(CLU[rows])[0]; k = cl.max() + 1
    s = np.bincount(cl, d, k); m = np.bincount(cl, None, k)
    rng = np.random.RandomState(seed); out = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.randint(0, k, k), minlength=k)
        out[b] = (w * s).sum() / (w * m).sum()
    return {"diff": float(d.mean()), "lo": float(np.percentile(out, 2.5)), "hi": float(np.percentile(out, 97.5)),
            "n": int(len(rows))}


def block(preds, rows, fvl=None, pairs=()):
    """Accuracy of every arm on rows by population, FVL MAE, and paired differences."""
    out = {"n": int(rows.sum()), "n_fvl_dependent": int((rows & DEP).sum()),
           "n_fvl_sensitive": int((rows & SENS).sum())}
    for pop, m in (("all", rows), ("fvl_dependent", rows & DEP), ("fvl_sensitive", rows & SENS)):
        out[pop] = {a: (float((p[m] == ref[m]).mean()) if m.any() else None) for a, p in preds.items()}
    if fvl:
        out["fvl_mae"] = {a: float(np.nanmean(np.abs(h[rows] - y[rows]))) for a, h in fvl.items()}
    for a, b_ in pairs:
        ca, cb = preds[a] == ref, preds[b_] == ref
        out[f"{a} minus {b_}"] = {pop: boot_diff(ca, cb, m) for pop, m in
                                   (("all", rows), ("fvl_dependent", rows & DEP))}
    return out


OUT = {"bootstrap": B, "seed": SEED, "languages": {l: LNAME[l] for l in LANGS}}

# ---- (1) language composition -------------------------------------------------------------
comp = lambda rows: {str(k): float(v) for k, v in pd.Series(lang_raw[rows]).value_counts(normalize=True).items()}
OUT["composition"] = {"training_partition": {"n": int((~TE).sum()), "share": comp(~TE)},
                      "test_set": {"n": int(TE.sum()), "share": comp(TE)},
                      "modeling_sample": {"n": n, "share": comp(np.ones(n, bool))}}
log("training text: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in list(OUT["composition"]["training_partition"]["share"].items())[:4]))

# ---- (2) reported held-out test set by language ---------------------------------------------
S = pd.read_parquet("data/strata_test_predictions.parquet").set_index("code")
idx = pd.Series(np.flatnonzero(TE), index=code[TE])[S.index.astype(str)].values   # one barcode is in both partitions
assert set(idx) == set(np.flatnonzero(TE))
HP_ = {}
for a, col in (("Two-stage model", "pred: Full model (two-stage)"), ("Category-mean imputation", "pred: Category-mean imputation"),
               ("Zero substitution", "pred: Zero substitution")):
    v = np.full(n, -1); v[idx] = S[col].str.lower().map(GR.index).values; HP_[a] = v
HP_["Operator estimate"] = OP_GRADE
assert (HP_["Two-stage model"][TE] == P.grade_from_model_heldout.str.lower().map(GR.index).values[TE]).all()
FV = {"Two-stage model": P.model_fvl_heldout.values.astype(float), "Operator estimate": OP0}
PAIRS = (("Two-stage model", "Category-mean imputation"), ("Two-stage model", "Operator estimate"))
OUT["held_out"] = {"all_languages": block(HP_, TE, FV, PAIRS)}
for l in LANGS:
    OUT["held_out"][l] = block(HP_, TE & (LANG == l), FV, PAIRS)
    x = OUT["held_out"][l]
    log(f"held-out {l}: n {x['n']}  dep {x['n_fvl_dependent']}  model {x['fvl_dependent']['Two-stage model']:.3f}  "
        f"catmean {x['fvl_dependent']['Category-mean imputation']:.3f}  operator {x['fvl_dependent']['Operator estimate']:.3f}")

# ---- (3) out-of-fold results of the reported model by language --------------------------------
for key, gcol, fcol in (("product_level_cv", "grade_from_model_cv", "model_fvl_cv"),
                        ("brand_grouped_cv", "grade_from_model_brandcv", "model_fvl_brandcv")):
    pr = {"Two-stage model": P[gcol].str.lower().map(GR.index).values, "Operator estimate": OP_GRADE}
    fv = {"Two-stage model": P[fcol].values.astype(float), "Operator estimate": OP0}
    OUT[key] = {l: block(pr, LANG == l, fv, (("Two-stage model", "Operator estimate"),)) for l in LANGS}


# ---- (4) and (5): TF-IDF against the multilingual embedding ----------------------------------
def tfidf_fit(trn):
    return TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True).fit(TEXT[trn])


def arms(trn, evl):
    tf = tfidf_fit(trn)
    Xt = lambda r: sp.hstack([sp.csr_matrix(Xnum[r]), tf.transform(TEXT[r])]).tocsr()
    Xe = lambda r: np.hstack([Xnum[r], EMB[r]])
    h_t = np.clip(lgb.LGBMRegressor(**HP).fit(Xt(trn), y[trn]).predict(Xt(evl)), 0, 100)
    h_e = np.clip(lgb.LGBMRegressor(**HP).fit(Xe(trn), y[trn]).predict(Xe(evl)), 0, 100)
    sc = StandardScaler().fit(Xnum[trn])
    Xl = lambda r: np.hstack([sc.transform(Xnum[r]), EMB[r]])
    h_l = np.clip(Ridge(alpha=1.0).fit(Xl(trn), y[trn]).predict(Xl(evl)), 0, 100)
    cm = pd.Series(y[trn]).groupby(CAT[trn]).mean()
    h_c = pd.Series(CAT[evl]).map(cm).fillna(y[trn].mean()).values
    return {"TF-IDF, boosting (reported)": h_t, "Multilingual embedding, boosting": h_e,
            "Multilingual embedding, linear": h_l, "Category-mean imputation": h_c}, tf


ARMS = ["TF-IDF, boosting (reported)", "Multilingual embedding, boosting", "Multilingual embedding, linear",
        "Category-mean imputation"]
EPAIRS = (("Multilingual embedding, boosting", "TF-IDF, boosting (reported)"),
          ("TF-IDF, boosting (reported)", "Operator estimate"),
          ("Multilingual embedding, boosting", "Operator estimate"))
allr = np.arange(n)
for scheme in ("product-level", "brand-grouped"):
    sp_ = (StratifiedKFold(5, shuffle=True, random_state=0).split(allr, ref) if scheme == "product-level" else
           StratifiedGroupKFold(5, shuffle=True, random_state=0).split(allr, ref, BRAND))
    H = {a: np.full(n, np.nan) for a in ARMS}
    for trn, evl in sp_:
        h, _ = arms(trn, evl)
        for a in ARMS:
            H[a][evl] = h[a]
    pr = {a: gr(allr, H[a]) for a in ARMS}; pr["Operator estimate"] = OP_GRADE; pr["Zero substitution"] = g0
    fv = {**H, "Operator estimate": OP0}
    OUT[f"embedding_{scheme}"] = {"all_languages": block(pr, np.ones(n, bool), fv, EPAIRS)}
    for l in LANGS:
        OUT[f"embedding_{scheme}"][l] = block(pr, LANG == l, fv, EPAIRS)
    x = OUT[f"embedding_{scheme}"]
    log(f"{scheme} CV, FVL-dependent: " + "  ".join(
        f"{l} tfidf {x[l]['fvl_dependent']['TF-IDF, boosting (reported)']:.3f} emb "
        f"{x[l]['fvl_dependent']['Multilingual embedding, boosting']:.3f}" for l in LANGS))

FR = LANG == "fr"
trn, evl = np.flatnonzero(FR), np.flatnonzero(~FR)
h, tf_fr = arms(trn, evl)
H = {a: np.full(n, np.nan) for a in ARMS}
for a in ARMS:
    H[a][evl] = h[a]
pr = {a: np.where(FR, -1, gr(allr, np.nan_to_num(H[a]))) for a in ARMS}
pr["Operator estimate"] = OP_GRADE; pr["Zero substitution"] = g0
fv = {**H, "Operator estimate": OP0}
OUT["language_transfer"] = {"n_train_french": int(FR.sum()), "all_non_french": block(pr, ~FR, fv, EPAIRS)}
for l in LANGS[1:]:
    OUT["language_transfer"][l] = block(pr, LANG == l, fv, EPAIRS)
x = OUT["language_transfer"]
log("French-trained, FVL-dependent: " + "  ".join(
    f"{l} tfidf {x[l]['fvl_dependent']['TF-IDF, boosting (reported)']:.3f} emb "
    f"{x[l]['fvl_dependent']['Multilingual embedding, boosting']:.3f} op {x[l]['fvl_dependent']['Operator estimate']:.3f}"
    for l in LANGS[1:]))

# vocabulary coverage: share of statements with no term of the vocabulary, and median matched terms
tf_rep = tfidf_fit(np.flatnonzero(~TE))
cov = {}
for name, tf in (("reported_vocabulary", tf_rep), ("french_only_vocabulary", tf_fr)):
    nz = np.diff(tf.transform(TEXT).tocsr().indptr)
    cov[name] = {l: {"zero_match_pct": float(100 * (nz[(LANG == l) & (TEXT != "")] == 0).mean()),
                     "median_terms": float(np.median(nz[LANG == l]))} for l in LANGS}
OUT["vocabulary_coverage"] = cov
log("coverage: " + json.dumps(cov))
json.dump(OUT, open("data/language_analysis.json", "w", encoding="utf-8"), indent=1)
log("[written] data/language_analysis.json")
