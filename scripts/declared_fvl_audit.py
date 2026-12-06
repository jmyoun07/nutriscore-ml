#!/usr/bin/env python3
"""
How manufacturer-declared FVL values were identified and what can be verified
about them (Reviewer 2, comment 4).

Identification is a property of the database rather than a judgement made here:
Open Food Facts records, per product, where the fruit, vegetable and legume
value came from, by setting one of a small set of misc_tags. A product carrying
en:nutrition-fruits-vegetables-legumes or en:nutrition-fruits-vegetables-nuts
has a value supplied with the product record rather than derived by the
operator; the estimate-from-ingredients and from-category tags mark the derived
cases. This script counts those tags and reports which numeric field carries the
value.

Verification is the harder half. A declared value cannot be checked against the
physical product, so three checks are reported that can be made from the data:

  1. agreement with the operator's own ingredient-based estimate, on the
     products that carry both;
  2. the entry pattern of the declared values, which shows how coarse they are;
  3. consistency with the ingredient statement, through three explicit flags.

The effect of the inconsistent records on the reported performance is then
measured, both by scoring them separately and by refitting with them removed.

Run: python declared_fvl_audit.py [path/to/food.parquet]
Writes data/declared_fvl_audit.json
"""
import sys, os, json, re, warnings
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import duckdb
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

warnings.filterwarnings("ignore")
PARQUET = sys.argv[1] if len(sys.argv) > 1 else "data/food.parquet"
RNG, B = 42, 2000
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)
OUT = {}

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
y = df.fvl_declared.values

# ---- 1. identification -------------------------------------------------------
con = duckdb.connect(); con.execute("PRAGMA threads=4")
if str(PARQUET).startswith('http'):
    con.execute('INSTALL httpfs; LOAD httpfs;')
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass


def nut(name):
    return (f"list_extract(list_transform(list_filter(nutriments, x -> x.name='{name}'), "
            f"x -> x['100g']),1)")


print("reading provenance tags and the operator's own estimate ...", flush=True)
# Local route (no snapshot rescan): tags and nutriment fields from the field extract,
# the operator estimate and the entered legumes flag from the dataset
# (rebuild_declared_local.py), the main language from data/declared_meta.parquet
# (fetch_declared_meta.py). Row order follows df.
ext = pd.read_parquet("data/fvl_field_extract_all.parquet").drop_duplicates("code").set_index("code")
lang_map = pd.read_parquet("data/declared_meta.parquet").drop_duplicates("code").set_index("code")["lang"]
tg = ext["fv_tags"].reindex(df["code"]).values
m = pd.DataFrame({
    "tag_legumes": [("en:nutrition-fruits-vegetables-legumes" in set(x)) if x is not None else False for x in tg],
    "tag_nuts": [("en:nutrition-fruits-vegetables-nuts" in set(x)) if x is not None else False for x in tg],
    "val_legumes": np.where(df["fvl_tag_legumes_entered"].values, df["fvl_declared"].values, np.nan),
    "est_from_text": df["fvl_operator_estimate"].values,
    "lang": lang_map.reindex(df["code"]).fillna("").values})

tag_leg = m["tag_legumes"].fillna(False).values.astype(bool)
tag_nut = m["tag_nuts"].fillna(False).values.astype(bool)
val_leg = m["val_legumes"].values.astype(float)
est = m["est_from_text"].values.astype(float)
lang = np.array([str(x) if isinstance(x, str) and x else "(not recorded)"
                 for x in m["lang"].values])

OUT["identification"] = dict(
    n=int(n),
    tag_legumes_only=int((tag_leg & ~tag_nut).sum()),
    tag_nuts_only=int((tag_nut & ~tag_leg).sum()),
    both_tags=int((tag_leg & tag_nut).sum()),
    # entered value read from the legumes field only when the 2023 computation tagged it
    # as entered; otherwise from the nuts field (see extract_declared.py)
    value_from_legumes_field=int(tag_leg.sum()),
    value_from_nuts_field_only=int((~tag_leg).sum()),
    legumes_field_present=int(np.isfinite(val_leg).sum()),
    tag_legumes_estimate=int(np.isfinite(est).sum()))
print(f"modeling sample {n:,}")
print(f"  legumes tag only {OUT['identification']['tag_legumes_only']:,}; "
      f"nuts tag only {OUT['identification']['tag_nuts_only']:,}; "
      f"both {OUT['identification']['both_tags']:,}")
print(f"  value taken from the legumes field {OUT['identification']['value_from_legumes_field']:,}"
      f"; from the nuts field {OUT['identification']['value_from_nuts_field_only']:,}")

# ---- 2. verification ---------------------------------------------------------
has_est = np.isfinite(est)
d_abs = np.abs(y - est)
OUT["agreement_with_operator_estimate"] = dict(
    n_with_both=int(has_est.sum()), pct_with_both=100 * has_est.mean(),
    mean_abs_diff=float(np.nanmean(d_abs[has_est])),
    median_abs_diff=float(np.nanmedian(d_abs[has_est])),
    pearson_r=float(np.corrcoef(y[has_est], est[has_est])[0, 1]),
    within_10_pct=float(100 * (d_abs[has_est] <= 10).mean()),
    diff_at_least_25_pct=float(100 * (d_abs[has_est] >= 25).mean()))
a = OUT["agreement_with_operator_estimate"]
print(f"\n  products carrying both a declared value and the operator's estimate: "
      f"{a['n_with_both']:,} ({a['pct_with_both']:.1f}%)")
print(f"    mean |difference| {a['mean_abs_diff']:.1f}, median {a['median_abs_diff']:.1f}, "
      f"r={a['pearson_r']:.3f}, within 10 points {a['within_10_pct']:.1f}%, "
      f"25 points or more apart {a['diff_at_least_25_pct']:.1f}%")

OUT["entry_pattern"] = dict(
    exactly_0=int((y == 0).sum()), exactly_100=int((y == 100).sum()),
    exactly_50=int((y == 50).sum()),
    multiple_of_10=int((np.isclose(y % 10, 0)).sum()),
    multiple_of_5=int((np.isclose(y % 5, 0)).sum()),
    integer=int((np.isclose(y % 1, 0)).sum()),
    mean=float(y.mean()), median=float(np.median(y)))
e = OUT["entry_pattern"]
print(f"  entry pattern: {100*e['exactly_0']/n:.1f}% exactly 0, "
      f"{100*e['exactly_100']/n:.1f}% exactly 100, "
      f"{100*e['multiple_of_10']/n:.1f}% a multiple of 10, "
      f"{100*e['integer']/n:.1f}% an integer")

# ---- 3. consistency with the ingredient statement ---------------------------
KW = (r"(fruit|vegetable|legume|tomato|apple|orange|carrot|potato|pea|bean|lentil|nut|almond|"
      r"fraise|pomme|tomate|légume|fruits|carotte|haricot|noiset|amande|olive|pomme de terre|"
      r"oignon|onion|spinach|épinard)")
hits = np.array([len(re.findall(KW, (t or "").lower())) for t in df.ingredients_text])

F1 = (y >= 5) & (hits == 0)                      # declared positive, text silent
F2 = (y == 0) & has_est & (est >= 25)            # declared zero, operator estimate substantial
F3 = has_est & (d_abs >= 25)                     # far from the operator's own estimate
FLAG = F1 | F2 | F3
OUT["inconsistency"] = dict(
    f1_declared_positive_text_silent=int(F1.sum()),
    f2_declared_zero_estimate_substantial=int(F2.sum()),
    f3_far_from_operator_estimate=int(F3.sum()),
    any_flag=int(FLAG.sum()), any_flag_pct=100 * FLAG.mean(),
    definitions={
        "f1": "declared FVL of 5 or more with no fruit, vegetable, legume or nut term in the "
              "ingredient statement",
        "f2": "declared FVL of zero where the operator's own ingredient-based estimate is 25 "
              "or more",
        "f3": "declared value and the operator's ingredient-based estimate 25 points or more "
              "apart"})
# Is the first flag a keyword-coverage artifact? The keyword list covers
# English, French and some Spanish, so a product whose statement is in another
# language can be flagged for a reason that has nothing to do with the value.
top = pd.Series(lang).value_counts().head(8).index.tolist()
OUT["flag1_by_language"] = {
    str(L): {"n_products": int((lang == L).sum()),
             "n_flagged": int((F1 & (lang == L)).sum()),
             "flag_rate_pct": float(100 * (F1 & (lang == L)).sum() / max((lang == L).sum(), 1))}
    for L in top}
cov = np.isin(lang, ["en", "fr", "es"])
OUT["flag1_language_coverage"] = dict(
    covered_n=int(cov.sum()), covered_flag_rate_pct=float(100 * F1[cov].mean()),
    uncovered_n=int((~cov).sum()), uncovered_flag_rate_pct=float(100 * F1[~cov].mean()))
f = OUT["inconsistency"]
print(f"\n  inconsistency flags: positive but text silent {f['f1_declared_positive_text_silent']:,}"
      f"; zero but estimate substantial {f['f2_declared_zero_estimate_substantial']:,}"
      f"; far from the estimate {f['f3_far_from_operator_estimate']:,}"
      f"; any {f['any_flag']:,} ({f['any_flag_pct']:.1f}%)")

# ---- 4. what the inconsistent records do to the reported performance --------
flags_list = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags_list[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])


idx = np.arange(n)
true_grade = np.array([grade_of(i, y[i]) for i in idx])
g0 = np.array([grade_of(i, 0.0) for i in idx])
sens = true_grade != g0
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)


def fit_predict(train_rows, eval_rows):
    tf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
    tf.fit(df.ingredients_text.iloc[train_rows])
    Xt = tf.transform(df.ingredients_text)
    build = lambda rows: sp.hstack([sp.csr_matrix(Xnum[rows]), Xt[rows]]).tocsr()
    mdl = lgb.LGBMRegressor(**HP).fit(build(train_rows), y[train_rows])
    hat = np.clip(mdl.predict(build(eval_rows)), 0, 100)
    return np.array([grade_of(i, v) for i, v in zip(eval_rows, hat)]), hat


print("\nfitting ...", flush=True)
g_full, hat_full = fit_predict(tr, te)
t_te = np.array([G2I[x] for x in true_grade[te]])
p_full = np.array([G2I[x] for x in g_full])
sm = sens[te]
fl_te = FLAG[te]

OUT["performance_by_flag"] = {}
for label, mask in (("flagged", fl_te), ("not flagged", ~fl_te)):
    s = mask & sm
    OUT["performance_by_flag"][label] = dict(
        n=int(mask.sum()), acc_all=float((p_full[mask] == t_te[mask]).mean()),
        n_sensitive=int(s.sum()),
        acc_sensitive=(float((p_full[s] == t_te[s]).mean()) if s.sum() else None),
        fvl_mae=float(np.abs(hat_full[mask] - y[te][mask]).mean()))
    r = OUT["performance_by_flag"][label]
    print(f"  {label:12} n={r['n']:,} acc={r['acc_all']:.3f} "
          f"sensitive n={r['n_sensitive']:,} acc={r['acc_sensitive']}")

# screened refit: drop the flagged records from training and evaluation alike
tr_s = tr[~FLAG[tr]]
te_s = te[~FLAG[te]]
g_scr, hat_scr = fit_predict(tr_s, te_s)
t_s = np.array([G2I[x] for x in true_grade[te_s]])
p_scr = np.array([G2I[x] for x in g_scr])
p_base = np.array([G2I[x] for x in g_full])[~FLAG[te]]
sm_s = sens[te_s]
rng = np.random.RandomState(RNG)
dl = []
for _ in range(B):
    bs = rng.choice(np.arange(len(te_s)), size=len(te_s), replace=True)
    s = bs[sm_s[bs]]
    if len(s) < 2:
        continue
    dl.append((p_scr[s] == t_s[s]).mean() - (p_base[s] == t_s[s]).mean())
v = np.array(dl)
rng_c = np.random.RandomState(RNG)
keep = rng_c.choice(tr, size=len(tr_s), replace=False)
g_ctl, _ = fit_predict(np.sort(keep), te_s)
p_ctl = np.array([G2I[x] for x in g_ctl])
dl_c = []
for _ in range(B):
    bs = rng_c.choice(np.arange(len(te_s)), size=len(te_s), replace=True)
    s_ = bs[sm_s[bs]]
    if len(s_) < 2:
        continue
    dl_c.append((p_scr[s_] == t_s[s_]).mean() - (p_ctl[s_] == t_s[s_]).mean())
vc = np.array(dl_c)
OUT["size_matched_control"] = dict(
    n_train=int(len(keep)),
    acc_sensitive_control=float((p_ctl[sm_s] == t_s[sm_s]).mean()),
    delta_screened_minus_control=float((p_scr[sm_s] == t_s[sm_s]).mean()
                                       - (p_ctl[sm_s] == t_s[sm_s]).mean()),
    lo=float(np.percentile(vc, 2.5)), hi=float(np.percentile(vc, 97.5)))
OUT["screened_refit"] = dict(
    n_train=int(len(tr_s)), n_eval=int(len(te_s)), n_sensitive=int(sm_s.sum()),
    acc_sensitive_screened=float((p_scr[sm_s] == t_s[sm_s]).mean()),
    acc_sensitive_unscreened_same_products=float((p_base[sm_s] == t_s[sm_s]).mean()),
    acc_all_screened=float((p_scr == t_s).mean()),
    acc_all_unscreened_same_products=float((p_base == t_s).mean()),
    fvl_mae_screened=float(np.abs(hat_scr - y[te_s]).mean()),
    delta=float((p_scr[sm_s] == t_s[sm_s]).mean() - (p_base[sm_s] == t_s[sm_s]).mean()),
    lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
r = OUT["screened_refit"]
print(f"\n  screened refit: train {r['n_train']:,}, evaluate {r['n_eval']:,} "
      f"(FVL-sensitive {r['n_sensitive']:,})")
print(f"    FVL-sensitive accuracy {r['acc_sensitive_screened']:.3f} screened vs "
      f"{r['acc_sensitive_unscreened_same_products']:.3f} unscreened on the same products, "
      f"difference {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")

with open("data/declared_fvl_audit.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
print("\n[written] data/declared_fvl_audit.json")
