#!/usr/bin/env python3
"""
Reference-grade error audit by product category, and its effect on the reported
model performance (Reviewer 1, comment 3).

The reference grade used for training and evaluation is a recomputation of the
official 2023 algorithm, which agrees with the grade published by the database
operator for 96.4% of complete-input products. The reviewer asks whether the
residual target-generation error, concentrated in beverages and in fats and oils,
inflates or distorts the reported grade-recovery accuracy -- a concern sharpened
by the fact that the FVL value enters the beverage sub-table on its own scale.

This script answers that on the declared-FVL development set, where both the
recomputed reference grade and the operator's published grade are available for
every product:

  1. concordance of the recomputed reference grade with the published grade,
     overall and by Nutri-Score category class, with each discordance localized
     to category routing (score agrees, grade differs) or input derivation
     (score differs);
  2. how often the FVL value is grade-determining, by category class;
  3. the reported metrics recomputed on the concordant held-out test subset, on
     the discordant subset, and within beverages, so that the contribution of
     reference-grade error to the headline numbers can be read directly.

Run: PYTHONPATH=scripts python scripts/reference_grade_audit.py [out.json]
"""
# The category-mean FVL feature was removed from the estimator: it put each
# training product's own declared value into the mean that product then received,
# and category_feature_audit.py shows the feature contributes nothing once that
# leak is removed. The category mean remains as an imputation BASELINE.
import sys, json, warnings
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

OUTJSON = sys.argv[1] if len(sys.argv) > 1 else "data/reference_grade_audit.json"
RNG = 42
B = 2000
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}
out = {}

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
flags = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]
print(f"declared-FVL development set: n = {n:,}")


def grade_of(i, fvl):
    r = df.iloc[i]
    fl = flags[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    s = compute_score_2023(x)
    return compute_grade_2023(s["score"], fl["is_beverage"], fl["is_water"],
                              fl["is_fat_oil_nuts_seeds"]), s["score"]


idx = np.arange(n)
y_fvl = df.fvl_declared.values
ref = [grade_of(i, y_fvl[i]) for i in idx]
true_grade = np.array([g for g, _ in ref])
my_score = np.array([s for _, s in ref])
grade0 = np.array([grade_of(i, 0.0)[0] for i in idx])
sensitive = true_grade != grade0

off_grade = df.grade_off.astype(str).str.lower().values
off_score = df.score_off.values
valid_off = np.isin(off_grade, list(GR))
print(f"products with a published grade in A-E: {valid_off.sum():,} ({100*valid_off.mean():.1f}%)")

# ------------------------- category class (single, priority-ordered) ---------
CLASSES = ["Water", "Beverages", "Cheese", "Fats, oils, nuts and seeds",
           "Red-meat products", "General foods"]


def cls_of(fl):
    if fl["is_water"]:
        return "Water"
    if fl["is_beverage"]:
        return "Beverages"
    if fl["is_cheese"]:
        return "Cheese"
    if fl["is_fat_oil_nuts_seeds"]:
        return "Fats, oils, nuts and seeds"
    if fl["is_red_meat_product"]:
        return "Red-meat products"
    return "General foods"


klass = np.array([cls_of(fl) for fl in flags])
concordant = valid_off & (true_grade == off_grade)
within1 = valid_off & (np.array([abs(G2I.get(a, 9) - G2I.get(b, 9)) for a, b in
                                 zip(true_grade, off_grade)]) <= 1)
score_same = valid_off & (my_score == off_score)

print("\n## 1. Reference-grade concordance with the published grade, by category class")
print(f"   {'class':30} {'n':>7} {'exact':>8} {'within 1':>9} {'cat/cutoff':>11} {'input':>8} "
      f"{'FVL-determining':>16}")
rows = []
for c in CLASSES + ["ALL"]:
    m = valid_off if c == "ALL" else (valid_off & (klass == c))
    if m.sum() == 0:
        continue
    disc = m & ~concordant
    cat_cause = int((disc & score_same).sum())
    inp_cause = int((disc & ~score_same).sum())
    r = dict(klass=c, n=int(m.sum()),
             exact_pct=100 * float(concordant[m].mean()),
             within1_pct=100 * float(within1[m].mean()),
             discordant_n=int(disc.sum()),
             cause_category_n=cat_cause, cause_input_n=inp_cause,
             fvl_sensitive_pct=100 * float(sensitive[m].mean()))
    rows.append(r)
    print(f"   {c:30} {r['n']:>7,} {r['exact_pct']:>7.1f}% {r['within1_pct']:>8.1f}% "
          f"{cat_cause:>11,} {inp_cause:>8,} {r['fvl_sensitive_pct']:>15.1f}%")
out["concordance_by_class"] = rows

print("\n## 2. How often the FVL value is grade-determining, by category class")
for c in CLASSES:
    m = klass == c
    if m.sum() == 0:
        continue
    print(f"   {c:30} n={m.sum():>6,}  FVL-determining {100*sensitive[m].mean():>5.1f}%")

# ------------------------- model, identical to Table 3 ----------------------
print("\n## 3. Refitting the Table 3 pipeline on the identical partition", flush=True)
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)
num = df[["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]].fillna(-1).values
tfidf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tfidf.fit(df.ingredients_text.iloc[tr])
Xtxt = tfidf.transform(df.ingredients_text)
cat_mean = df.iloc[tr].groupby("cat_leaf")["fvl_declared"].mean()
gm = float(df.fvl_declared.iloc[tr].mean())
catf = df.cat_leaf.map(cat_mean).fillna(gm).values.reshape(-1, 1)


def build(rows):
    return sp.hstack([sp.csr_matrix(num[rows]), Xtxt[rows]]).tocsr()


model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
                          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)
model.fit(build(tr), y_fvl[tr])
pred_full = np.clip(model.predict(build(te)), 0, 100)
pred_cat = df.cat_leaf.iloc[te].map(cat_mean).fillna(gm).values
g_full = np.array([grade_of(i, f)[0] for i, f in zip(te, pred_full)])
g_cat = np.array([grade_of(i, f)[0] for i, f in zip(te, pred_cat)])
g_zero = np.array([grade0[i] for i in te])

tg = true_grade[te]
ti = np.array([G2I[x] for x in tg])
gi_f = np.array([G2I[x] for x in g_full])
gi_c = np.array([G2I[x] for x in g_cat])
gi_z = np.array([G2I[x] for x in g_zero])
sm = sensitive[te]
conc_te = concordant[te]
kl_te = klass[te]
print(f"   test n = {len(te):,}; FVL-sensitive n = {sm.sum():,}; "
      f"reference concordant with the published grade n = {conc_te.sum():,} "
      f"({100*conc_te.mean():.1f}%)")


def metrics(mask, label):
    if mask.sum() < 2:
        return None
    def aq(p):
        acc = (p[mask] == ti[mask]).mean()
        qwk = (cohen_kappa_score(ti[mask], p[mask], weights="quadratic", labels=list(range(5)))
               if len(set(ti[mask])) > 1 else float("nan"))
        return float(acc), float(qwk)
    af, qf = aq(gi_f)
    ac, qc = aq(gi_c)
    az, qz = aq(gi_z)
    ms = mask & sm
    if ms.sum() >= 2:
        asf = float((gi_f[ms] == ti[ms]).mean())
        asc = float((gi_c[ms] == ti[ms]).mean())
        qsf = float(cohen_kappa_score(ti[ms], gi_f[ms], weights="quadratic", labels=list(range(5))))
    else:
        asf = asc = qsf = float("nan")
    d = dict(label=label, n=int(mask.sum()), n_sens=int(ms.sum()),
             acc_full=af, qwk_full=qf, acc_cat=ac, qwk_cat=qc, acc_zero=az,
             acc_sens_full=asf, acc_sens_cat=asc, qwk_sens_full=qsf,
             fvl_mae=float(mean_absolute_error(y_fvl[te][mask], pred_full[mask])))
    print(f"   {label:40} n={d['n']:>5,}  acc={af:.3f} QWK={qf:.3f} | "
          f"SENS n={d['n_sens']:>4,} acc={asf:.3f} (cat-mean {asc:.3f}) QWK={qsf:.3f} | "
          f"FVL MAE={d['fvl_mae']:.1f}")
    return d


print("\n## 4. Reported metrics by reference-grade concordance", flush=True)
allmask = np.ones(len(te), dtype=bool)
out["by_concordance"] = [
    metrics(allmask, "All held-out test products"),
    metrics(conc_te, "Reference concordant with published"),
    metrics(~conc_te, "Reference discordant with published"),
]

print("\n## 5. Reported metrics by category class", flush=True)
out["by_class"] = []
for c in CLASSES:
    m = kl_te == c
    if m.sum() >= 2:
        out["by_class"].append(metrics(m, c))
print("\n   Beverages only, restricted to concordant reference:", flush=True)
out["beverages_concordant"] = metrics((kl_te == "Beverages") & conc_te,
                                      "Beverages, concordant reference")

# ------------------------- bootstrap of the concordance contrast ------------
print(f"\n## 6. Bootstrap ({B} resamples): FVL-sensitive accuracy, all vs concordant", flush=True)
rng = np.random.RandomState(RNG)
nt = len(te)
a_all, a_conc, d_ac = [], [], []
for _ in range(B):
    bs = rng.choice(np.arange(nt), size=nt, replace=True)
    s1 = bs[sm[bs]]
    s2 = bs[sm[bs] & conc_te[bs]]
    if len(s1) < 2 or len(s2) < 2:
        continue
    v1 = float((gi_f[s1] == ti[s1]).mean())
    v2 = float((gi_f[s2] == ti[s2]).mean())
    a_all.append(v1)
    a_conc.append(v2)
    d_ac.append(v2 - v1)


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


pa = float((gi_f[sm] == ti[sm]).mean())
mc = sm & conc_te
pc = float((gi_f[mc] == ti[mc]).mean())
la, ha = ci(a_all)
lc, hc = ci(a_conc)
ld, hd = ci(d_ac)
print(f"   all FVL-sensitive        acc {pa:.3f}  95% CI [{la:.3f}, {ha:.3f}]  (n={sm.sum():,})")
print(f"   concordant FVL-sensitive acc {pc:.3f}  95% CI [{lc:.3f}, {hc:.3f}]  (n={mc.sum():,})")
print(f"   difference               {pc-pa:+.3f}  95% CI [{ld:+.3f}, {hd:+.3f}]")
out["bootstrap"] = dict(acc_all=pa, acc_all_ci=[la, ha], acc_conc=pc, acc_conc_ci=[lc, hc],
                        diff=pc - pa, diff_ci=[ld, hd],
                        n_sens=int(sm.sum()), n_sens_conc=int(mc.sum()))

with open(OUTJSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(f"\n[written] {OUTJSON}")
