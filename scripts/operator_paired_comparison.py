#!/usr/bin/env python3
"""
Paired comparison of the reported estimator with the operator's ingredient-based FVL
estimate (Reviewer 1, comment 4).

  A. Coverage of the operator's estimate. The operator's recipe estimator runs inside
     its own server software and its output is stored in the snapshot; the share of
     every declared-tag product (not only the modeling sample) that carries it is
     counted, with the reason it is absent where it is.
  B. Declared value against the operator's estimate on the largest declared sample
     available: every declared-tag product whose entered value lies in 0-100 and that
     carries an estimate (FVL level; Bland-Altman bias and limits of agreement), and,
     where a grade can be computed (modeling sample), the grade the estimate gives.
     The estimate is not fitted to these data, so no split is needed for it.
  C. Product-level paired comparison of the reported estimator against the operator's
     estimate: grade correct/incorrect for each product under each method (McNemar
     discordant pairs, exact test), the paired accuracy difference with a cluster
     bootstrap interval, and the paired difference in absolute FVL error. Three
     evaluation sets: the reported held-out test set; out-of-fold predictions of
     product-level 4-fold cross-validation (every product of the modeling sample);
     and out-of-fold predictions of brand-grouped 4-fold cross-validation.
  D. Precision: the minimum difference detectable with 80% power (two-sided 0.05) for
     each comparison, from its observed discordance, and the decision against a
     superiority margin of 0 and a practical margin of 0.05.
  E. Quadratic weighted kappa (QWK) of each method against the reference grade, with the
     paired QWK difference in the same cluster bootstrap (Reviewer 2, comment 13), and
     accuracy within the overestimation-exposed and FVL-invariant strata (Table 4).

Run: python scripts/operator_paired_comparison.py
Writes data/operator_paired_comparison.json, data/paired_predictions.parquet
"""
import sys, os, json, re, unicodedata, warnings, time
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

warnings.filterwarnings("ignore")
RNG, B, K, SIM, MARGIN = 42, 2000, 4, 0.90, 0.05
G2I = {g: i for i, g in enumerate("abcde")}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)
T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
OUT = {"margin": MARGIN, "bootstrap": B, "folds": K}

# ---- A/B. the largest declared sample: every declared-tag product -------------------
ext = pd.read_parquet("data/fvl_field_extract_all.parquet")


def val(v, name):
    if v is None:
        return np.nan
    for x in v:
        if x["name"] == name:
            return x["100g"] if x["100g"] is not None else np.nan
    return np.nan


tags = [set(t) if t is not None else set() for t in ext.fv_tags]
v_leg = np.array([val(v, "fruits-vegetables-legumes") for v in ext.fv_nutr], float)
v_nuts = np.array([val(v, "fruits-vegetables-nuts") for v in ext.fv_nutr], float)
v_leg_e = np.array([val(v, "fruits-vegetables-legumes-estimate-from-ingredients")
                    for v in ext.fv_nutr], float)
v_nuts_e = np.array([val(v, "fruits-vegetables-nuts-estimate-from-ingredients")
                     for v in ext.fv_nutr], float)
tag_leg = np.array(["en:nutrition-fruits-vegetables-legumes" in t for t in tags])
tag_leg_est = np.array(["en:nutrition-fruits-vegetables-legumes-estimate-from-ingredients" in t
                        for t in tags])
entered = np.where(tag_leg, v_leg, v_nuts)
est = np.where(tag_leg_est, np.where(np.isnan(v_leg_e), v_leg, v_leg_e),
               np.where(np.isnan(v_leg_e), v_nuts_e, v_leg_e))
has_est = ~np.isnan(est)
est = np.clip(est, 0, 100)   # admissible range, as for the model (NaN kept)
N_EXT = len(ext)
OUT["coverage_all_declared"] = dict(
    n=int(N_EXT), with_estimate=int(has_est.sum()), pct=float(100 * has_est.mean()),
    without_estimate=int((~has_est).sum()),
    without_estimate_legumes_value_entered=int(((~has_est) & tag_leg).sum()))
log("coverage:", OUT["coverage_all_declared"])


def agreement(a, b):
    d = b - a
    ad = np.abs(d)
    return dict(n=int(len(a)), mae=float(ad.mean()), median_abs=float(np.median(ad)),
                pearson_r=float(np.corrcoef(a, b)[0, 1]),
                spearman_rho=float(stats.spearmanr(a, b).correlation),
                bias_estimate_minus_declared=float(d.mean()),
                loa=[float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))],
                within_5_pct=float(100 * (ad <= 5).mean()), within_10_pct=float(100 * (ad <= 10).mean()),
                at_least_25_pct=float(100 * (ad >= 25).mean()),
                estimate_higher_pct=float(100 * (d > 0).mean()),
                estimate_lower_pct=float(100 * (d < 0).mean()))


ok_all = has_est & ~np.isnan(entered) & (entered >= 0) & (entered <= 100)
OUT["fvl_agreement_all_declared"] = agreement(entered[ok_all], est[ok_all])
log("FVL agreement, all declared:", {k: v for k, v in OUT["fvl_agreement_all_declared"].items()
                                     if k in ("n", "mae", "pearson_r", "loa")})

# ---- modeling sample ---------------------------------------------------------------
df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
y = df.fvl_declared.values.astype(float)
op_raw = df.fvl_operator_estimate.values.astype(float)   # as stored (written to the paired file)
op = np.clip(op_raw, 0, 100)  # stored values above 100 (or below 0) are clipped to the admissible range, as the model's are
has_op = ~np.isnan(op)
op0 = np.where(has_op, op, 0.0)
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
g_op = np.array([grade_of(i, op0[i]) for i in idx])
S1, DEP = true != g0, g0 != g100
OUT["fvl_agreement_modeling_sample"] = agreement(y[has_op], op[has_op])
OUT["operator_grade_modeling_sample"] = {
    pop: dict(n=int(m.sum()), acc=float((g_op[m] == true[m]).mean()),
              n_with_estimate=int((m & has_op).sum()),
              acc_with_estimate=float((g_op[m & has_op] == true[m & has_op]).mean()))
    for pop, m in (("fvl_sensitive", S1), ("fvl_dependent", DEP), ("all", np.ones(n, bool)))}
log("operator grade accuracy, modeling sample:", OUT["operator_grade_modeling_sample"]["fvl_sensitive"])

# ---- groups: brand (folds) and recipe-family-or-packer (bootstrap clusters) ---------
meta = pd.read_parquet("data/related_meta.parquet").drop_duplicates("code").set_index("code")
meta = meta.reindex(df["code"])
as_list = lambda v: [str(x) for x in v] if v is not None and not isinstance(v, float) else []
brand = [as_list(v)[:1] for v in meta["brands_tags"].values]
packers = [[p for p in as_list(v) if not p.startswith("fsc") and re.search(r"\d", p)]
           for v in meta["emb_codes_tags"].values]


def norm(t):
    t = unicodedata.normalize("NFKD", str(t or "").lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"\d+([.,]\d+)?\s*%?", " ", t)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z]+", " ", t)).strip()


V = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit_transform(
    [norm(t) for t in df.ingredients_text]).tocsr()
pr, pc = [], []
for a in range(0, n, 1500):
    blk = (V[a:a + 1500] @ V.T).tocoo()
    keep = (blk.data >= SIM) & (blk.row + a != blk.col)
    pr.append(blk.row[keep] + a); pc.append(blk.col[keep])
pr, pc = np.concatenate(pr), np.concatenate(pc)


def key_pairs(keys):
    first, r, c = {}, [], []
    for i, ks in enumerate(keys):
        for k in ks:
            if k in first:
                r.append(i); c.append(first[k])
            else:
                first[k] = i
    return np.array(r, int), np.array(c, int)


def comps(r, c):
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return connected_components(A, directed=False)[1]


kr, kc = key_pairs(packers)
CL = comps(np.concatenate([pr, kr]), np.concatenate([pc, kc]))
br, bc = key_pairs(brand)
BRAND = comps(br, bc)

# ---- C. the reported estimator: held-out and out-of-fold predictions -----------------
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)


def fit_predict(trn, evl):
    tf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
    tf.fit(df.ingredients_text.iloc[trn])
    Xt = tf.transform(df.ingredients_text)
    build = lambda r: sp.hstack([sp.csr_matrix(Xnum[r]), Xt[r]]).tocsr()
    return np.clip(lgb.LGBMRegressor(**HP).fit(build(trn), y[trn]).predict(build(evl)), 0, 100)


tr, te = train_test_split(idx, test_size=0.25, random_state=RNG,
                          stratify=np.array(list("abcde"))[true])
PRED = {}
log("reported split ...")
hat = np.full(n, np.nan); hat[te] = fit_predict(tr, te); PRED["held-out test set"] = (te, hat)
for name, splitter in (("product-level cross-validation",
                        StratifiedKFold(K, shuffle=True, random_state=RNG).split(idx, true)),
                       ("brand-grouped cross-validation",
                        StratifiedGroupKFold(K, shuffle=True, random_state=RNG).split(idx, true, BRAND))):
    log(name, "...")
    h = np.full(n, np.nan)
    for trn, evl in splitter:
        h[evl] = fit_predict(trn, evl)
    PRED[name] = (idx, h)


def mdd(p10, p01, m, power=0.80, alpha=0.05):
    """Minimum detectable paired difference in proportions (normal approximation)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return float((za + zb) * np.sqrt(max(p10 + p01 - (p10 - p01) ** 2, 1e-12) / m))


def qwk(a, b, k=5):
    """Quadratic weighted kappa of two integer grade vectors (0-4)."""
    O = np.bincount(a * k + b, minlength=k * k).reshape(k, k).astype(float)
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def paired(rows, hat_rows, label):
    g_m = np.array([grade_of(i, v) for i, v in zip(rows, hat_rows)])
    res = {}
    cl = CL[rows]
    uniq, inv = np.unique(cl, return_inverse=True)
    members = [[] for _ in uniq]
    for j, g in enumerate(inv):
        members[g].append(j)
    members = [np.array(m) for m in members]
    for pop, mask in (("fvl_sensitive", S1[rows]), ("fvl_dependent", DEP[rows]),
                      ("all", np.ones(len(rows), bool)),
                      ("fvl_sensitive_with_estimate", (S1 & has_op)[rows]),
                      ("overestimation_exposed", (DEP & ~S1)[rows]), ("fvl_invariant", (~DEP)[rows])):
        t = true[rows]
        cm, co = g_m == t, g_op[rows] == t
        em, eo = np.abs(hat_rows - y[rows]), np.abs(op0[rows] - y[rows])
        b = int((cm & ~co & mask).sum()); c = int((~cm & co & mask).sum())
        m_ = int(mask.sum())
        p_exact = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
        rng = np.random.RandomState(RNG)
        dl, de, dq = [], [], []
        for _ in range(B):
            s = np.concatenate([members[g] for g in rng.randint(0, len(uniq), len(uniq))])
            s = s[mask[s]]
            if len(s) < 2:
                continue
            dl.append(cm[s].mean() - co[s].mean()); de.append(em[s].mean() - eo[s].mean())
            dq.append(qwk(t[s], g_m[s]) - qwk(t[s], g_op[rows][s]))
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        delta = float(cm[mask].mean() - co[mask].mean())
        dci = ci(dl)
        res[pop] = dict(
            n=m_, acc_model=float(cm[mask].mean()), acc_operator=float(co[mask].mean()),
            both_correct=int((cm & co & mask).sum()), both_wrong=int((~cm & ~co & mask).sum()),
            model_only=b, operator_only=c, mcnemar_exact_p=p_exact,
            delta=delta, delta_ci=dci,
            mae_model=float(em[mask].mean()), mae_operator=float(eo[mask].mean()),
            mae_diff=float(em[mask].mean() - eo[mask].mean()), mae_diff_ci=ci(de),
            wilcoxon_p=float(stats.wilcoxon(em[mask], eo[mask]).pvalue),
            mdd_80=mdd(b / m_, c / m_, m_),
            superior=bool(dci[0] > 0), superior_by_margin=bool(dci[0] > MARGIN),
            noninferior_at_margin=bool(dci[0] > -MARGIN),
            qwk_model=qwk(t[mask], g_m[mask]), qwk_operator=qwk(t[mask], g_op[rows][mask]),
            qwk_diff_ci=ci([d for d in dq if not np.isnan(d)]))
        res[pop]["qwk_diff"] = res[pop]["qwk_model"] - res[pop]["qwk_operator"]
    r = res["fvl_sensitive"]
    log(f"{label}: FVL-sensitive n={r['n']:,}  model {r['acc_model']:.3f}  operator "
        f"{r['acc_operator']:.3f}  model-only {r['model_only']}  operator-only {r['operator_only']}  "
        f"delta {r['delta']:+.3f} [{r['delta_ci'][0]:+.3f}, {r['delta_ci'][1]:+.3f}]  "
        f"McNemar p={r['mcnemar_exact_p']:.3g}  MDD80={r['mdd_80']:.3f}  "
        f"MAE {r['mae_model']:.1f} vs {r['mae_operator']:.1f}")
    return res, g_m


OUT["paired"] = {}
cols = {}
for name, (rows, h) in PRED.items():
    OUT["paired"][name], gm = paired(rows, h[rows], name)
    cols[name] = (rows, h, gm)

# ---- per-product table (Supplementary Data S1) ---------------------------------------
GR = np.array(list("ABCDE"))
stratum = np.where(S1, "FVL-sensitive", np.where(DEP, "Overestimation-exposed", "FVL-invariant"))
tab = pd.DataFrame({
    "code": df.code.values, "leaf_category": df.cat_leaf.values, "market": df.country1.values,
    "brand": [b[0] if b else "" for b in brand],
    "declared_fvl": y, "operator_estimate_fvl": op_raw,
    "reference_grade": GR[true], "grade_at_fvl_0": GR[g0], "grade_at_fvl_100": GR[g100],
    "stratum": stratum, "grade_from_operator_estimate": GR[g_op],
    "in_reported_test_set": np.isin(idx, te)})
for name, short in (("held-out test set", "heldout"), ("product-level cross-validation", "cv"),
                    ("brand-grouped cross-validation", "brandcv")):
    rows, h, gm = cols[name]
    col_g = np.full(n, "", object); col_g[rows] = GR[gm]
    tab[f"model_fvl_{short}"] = np.round(h, 2)
    tab[f"grade_from_model_{short}"] = col_g
tab.to_parquet("data/paired_predictions.parquet", index=False)
with open("data/operator_paired_comparison.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
log("[written] data/operator_paired_comparison.json, data/paired_predictions.parquet")
