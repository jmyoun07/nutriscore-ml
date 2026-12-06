#!/usr/bin/env python3
"""
How much the FDC grade-impact analysis depends on the category-specific rules of the
Nutri-Score (Reviewer 1, comment 5).

The FVL estimator uses no category feature, but the scorer does: the beverage, water,
cheese, fat-oil-nuts-seeds and red-meat rules select the sub-table and the thresholds,
and FDC carries no Nutri-Score category. This script quantifies that dependence.

  1. Development set. Grade from the declared value with the taxonomy flags against the
     grade with every product treated as a general food: how often the category rules
     alone change the grade.
  2. FDC, whole label-complete set. Grade at the same FVL value (zero, and the model
     estimate) under the general-food treatment and under the keyword mapping of
     branded_food_category: how often the two treatments disagree.
  3. FDC records whose barcode is also in the OFF snapshot. The keyword mapping is
     checked against flags derived from the OFF category taxonomy (agreement,
     sensitivity, positive predictive value, Cohen's kappa per flag), and the grade at
     the model estimate under the keyword mapping, and under the general treatment, is
     compared with the grade under the OFF taxonomy flags; the grade-change rate
     relative to zero substitution is recomputed under the taxonomy flags.

Run: PYTHONPATH=scripts python scripts/fdc_category_audit.py
Needs data/fdc_records.parquet (usda_readiness.py) and data/fdc_off_categories.parquet
(fetch_fdc_off_categories.py). Writes data/fdc_category_audit.json
"""
import sys, os, json, warnings
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

warnings.filterwarnings("ignore")
G2I = {g: i for i, g in enumerate("abcde")}
NAMES = ["is_beverage", "is_water", "is_cheese", "is_fat_oil_nuts_seeds",
         "is_red_meat_product", "has_non_nutritive_sweetener"]
OUT = {}


def grade(r, fvl, fl):
    x = NutriInput(energy=r[0], sugars=r[1], saturated_fat=r[2], fat=r[3], salt=r[4],
                   fiber=r[5], proteins=r[6], fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])


GEN = {k: False for k in NAMES}

# ---- 1. development set ------------------------------------------------------------
df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
X = df[["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]].values.astype(float)
fl_off = [flags_from_categories(ct, sw) for ct, sw in zip(df.categories_tags, df.sweet)]
g_tax = np.array([grade(X[i], df.fvl_declared[i], fl_off[i]) for i in range(len(df))])
g_gen = np.array([grade(X[i], df.fvl_declared[i], GEN) for i in range(len(df))])
any_flag = np.array([any(f[k] for k in NAMES[:5]) for f in fl_off])
OUT["development_set"] = dict(
    n=int(len(df)), with_any_category_flag=int(any_flag.sum()),
    with_any_category_flag_pct=float(100 * any_flag.mean()),
    grade_differs_general_vs_taxonomy=int((g_tax != g_gen).sum()),
    grade_differs_pct=float(100 * (g_tax != g_gen).mean()),
    grade_differs_pct_among_flagged=float(100 * (g_tax != g_gen)[any_flag].mean()))
print("development set:", OUT["development_set"], flush=True)

# ---- 2. FDC, general vs keyword mapping --------------------------------------------
rec = pd.read_parquet("data/fdc_records.parquet")
N = len(rec)
mapped_any = rec[[f"map_{k}" for k in NAMES[:5]]].any(axis=1).values
OUT["fdc_all"] = dict(
    n=int(N), mapped_any_flag=int(mapped_any.sum()), mapped_any_flag_pct=float(100 * mapped_any.mean()),
    grade_differs_at_zero_pct=float(100 * (rec.g0_general != rec.g0_mapped).mean()),
    grade_differs_at_estimate_pct=float(100 * (rec.gm_general != rec.gm_mapped).mean()),
    grade_differs_at_estimate_n=int((rec.gm_general != rec.gm_mapped).sum()),
    grade_differs_at_estimate_pct_among_mapped=float(
        100 * (rec.gm_general != rec.gm_mapped)[mapped_any].mean()))
print("FDC general vs mapped:", OUT["fdc_all"], flush=True)

# ---- 3. FDC records also in OFF -------------------------------------------------------
cat = pd.read_parquet("data/fdc_off_categories.parquet")
cat = cat[cat.categories_tags.map(lambda v: v is not None and len(v) > 0)]
cat = cat.drop_duplicates("code_norm").set_index("code_norm")
m = rec[rec.code_norm.isin(cat.index)].reset_index(drop=True)
M = len(m)
OUT["matched"] = dict(n=int(M), pct_of_fdc=float(100 * M / N))
print(f"FDC records with OFF categories: {M:,} ({100*M/N:.1f}%)", flush=True)
c_ = cat.loc[m.code_norm]
tax = [flags_from_categories(ct, sw) for ct, sw in zip(c_.categories_tags, c_.sweet)]
T = np.array([[f[k] for k in NAMES] for f in tax], bool)
Mp = m[[f"map_{k}" for k in NAMES]].values.astype(bool)
OUT["flag_agreement"] = {}
for j, k in enumerate(NAMES):
    t, p = T[:, j], Mp[:, j]
    OUT["flag_agreement"][k] = dict(
        taxonomy_n=int(t.sum()), mapping_n=int(p.sum()),
        agreement_pct=float(100 * (t == p).mean()),
        sensitivity=float((p & t).sum() / max(t.sum(), 1)),
        ppv=float((p & t).sum() / max(p.sum(), 1)),
        kappa=float(cohen_kappa_score(t, p)) if t.any() or p.any() else None)
    print(f"  {k:30} tax {t.sum():>8,} map {p.sum():>8,}  sens {OUT['flag_agreement'][k]['sensitivity']:.2f} "
          f"ppv {OUT['flag_agreement'][k]['ppv']:.2f}  kappa {OUT['flag_agreement'][k]['kappa']}", flush=True)

Xm = m[["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "protein"]].values.astype(float)
Xm = np.nan_to_num(Xm, nan=-1.0)
fv = m.fvl_model.values.astype(float)
gt0 = np.array([grade(Xm[i], 0.0, tax[i]) for i in range(M)])
gtm = np.array([grade(Xm[i], fv[i], tax[i]) for i in range(M)])
gi = lambda g: np.array([G2I[x] for x in g])
gm_map, gm_gen = m.gm_mapped.values, m.gm_general.values
ch_tax = gi(gt0) != gi(gtm)
ch_map = m.g0_mapped.values != gm_map
ch_gen = m.g0_general.values != gm_gen
OUT["matched_grades"] = dict(
    mapped_equals_taxonomy_pct=float(100 * (gm_map == gtm).mean()),
    general_equals_taxonomy_pct=float(100 * (gm_gen == gtm).mean()),
    mapped_within_one_pct=float(100 * (np.abs(gi(gm_map) - gi(gtm)) <= 1).mean()),
    changed_vs_zero_pct_taxonomy=float(100 * ch_tax.mean()),
    changed_vs_zero_pct_mapped=float(100 * ch_map.mean()),
    changed_vs_zero_pct_general=float(100 * ch_gen.mean()),
    changed_same_product_mapped_vs_taxonomy_pct=float(100 * (ch_map == ch_tax).mean()),
    changed_more_favorable_share_taxonomy=float(
        100 * ((gi(gtm) < gi(gt0)) & ch_tax).sum() / max(ch_tax.sum(), 1)))
print("matched grades:", OUT["matched_grades"], flush=True)
with open("data/fdc_category_audit.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
print("[written] data/fdc_category_audit.json")
